"""Dynamic drop-in Arctic river basin registry, Pydantic validation, auto-GeoJSON & Kolyma template.

100% offline, in-memory session registry:
- Never mutates static files on disk (data/regions_2026.json or data/precomputed_2026.json).
- Prevents overwriting built-in regions (yakutia_2026, evenkia_2026).
- Generates valid RFC 7946 GeoJSON automatically when custom JSON omits explicit geometry.
"""

from __future__ import annotations

import copy
from datetime import date
import math
import re
import threading
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from solver.models import Provenance

REQUIRED_FLEET_TYPES: tuple[str, ...] = (
    "RIVER_STANDARD",
    "LIGHTERAGE_BARGE",
    "WINTER_ROAD",
    "AVIATION_AN26",
)
_REGION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_REGISTRY_LOCK = threading.RLock()
_DYNAMIC_REGIONS: dict[str, dict[str, Any]] = {}
_DYNAMIC_GEOJSON: dict[str, dict[str, Any]] = {}
_DYNAMIC_SENSITIVITY_CACHE: dict[str, dict[str, Any]] = {}


def _assert_finite_nested(value: Any, field_name: str) -> None:
    """Recursively reject NaN / Infinity floats anywhere in drop-in payloads or GeoJSON."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"Поле '{field_name}' содержит недопустимое нечисловое или бесконечное значение ({value!r})"
            )
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _assert_finite_nested(item, field_name)
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _assert_finite_nested(v, f"{field_name}.{k}")


class HydrologySeriesPoint(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    period: str = Field(min_length=1, max_length=64)
    depth_cm: float = Field(ge=0.0, le=3000.0, allow_inf_nan=False)
    discharge_m3s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    water_temp_c: float | None = Field(default=None, allow_inf_nan=False)


class DropInCenter(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    lat: float = Field(ge=-90.0, le=90.0, allow_inf_nan=False)
    lon: float = Field(ge=-180.0, le=180.0, allow_inf_nan=False)
    zoom: float = Field(default=5.0, ge=1.0, le=18.0, allow_inf_nan=False)


class DropInCarrier(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    name: str = Field(min_length=2, max_length=200)
    daily_operating_cost_rub: int = Field(default=225000, gt=0)
    demurrage_rate_rub_per_day: int = Field(default=225000, gt=0)
    total_arctic_fleet_vessels: int | None = Field(default=None, ge=1)
    affected_vessels_count: int = Field(default=16, ge=1)
    base_load_factor_pct: float = Field(default=83.0, ge=10.0, le=100.0)
    lighterage_load_factor_pct: float = Field(default=62.0, ge=10.0, le=100.0)
    notes_ru: str = Field(default="Оперативный профиль перевозчика подключённого бассейна.")
    provenance: Provenance = "ASSUMPTION"


class DropInNavConstraints(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    under_keel_clearance_cm: int = Field(default=15, ge=5, le=80)
    accelerate_cost_premium_pct: float = Field(default=14.0, ge=0.0, le=100.0)
    cat1_perishable_aviation_share: float = Field(default=0.025, ge=0.001, le=0.5)
    calm_navigation_recovery_share: float = Field(default=0.65, ge=0.0, le=1.0)
    unmet_cat2_penalty_rub_per_ton: float = Field(default=120000.0, gt=0.0)
    provenance: Provenance = "ASSUMPTION"


class DropInHistorical(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    summary: str = Field(
        default="Пользовательский арктический бассейн: оценка рисков обмеления и план корректировки."
    )
    navigation_start_date: str = Field(default="2026-06-08")
    disruption_type: str = Field(default="summer_low_water")
    disruption_date: str | None = Field(default="2026-08-15")
    disruption_label_ru: str = Field(default="Летняя межень на лимитирующих перекатах")
    storm_date: str | None = Field(default=None)
    freeze_up_date: str = Field(default="2026-10-10")
    winter_road_open_date: str = Field(default="2027-01-06")
    dead_gap_days: int = Field(default=88, ge=7, le=260)
    climate_dead_gap_days: int | None = Field(default=None, ge=7, le=260)
    logistics_cutoff_gap_days: int | None = Field(default=None, ge=7, le=300)
    fact_shortfall_tons: float | None = Field(default=None, ge=0.0)
    fact_emergency_aviation_tons: float | None = Field(default=None, ge=0.0)
    fact_emergency_aviation_flights: int | None = Field(default=None, ge=0)
    fact_emergency_winter_road_tons: float | None = Field(default=None, ge=0.0)
    provenance_notes: str = Field(
        default="Динамическая конфигурация бассейна (ASSUMPTION), загруженная через API без правки кода."
    )

    @field_validator("navigation_start_date", "freeze_up_date", "winter_road_open_date")
    @classmethod
    def _validate_iso_date(cls, val: str) -> str:
        s = val.strip()
        if not _ISO_DATE_RE.fullmatch(s):
            raise ValueError(f"Дата '{val}' должна быть в формате YYYY-MM-DD")
        try:
            date.fromisoformat(s)
        except ValueError as exc:
            raise ValueError(f"Некорректная календарная дата '{val}'") from exc
        return s

    @field_validator("disruption_date", "storm_date")
    @classmethod
    def _validate_opt_iso_date(cls, val: str | None) -> str | None:
        if val is None or not str(val).strip():
            return None
        s = str(val).strip()
        if not _ISO_DATE_RE.fullmatch(s):
            raise ValueError(f"Дата '{val}' должна быть в формате YYYY-MM-DD")
        try:
            date.fromisoformat(s)
        except ValueError as exc:
            raise ValueError(f"Некорректная календарная дата '{val}'") from exc
        return s

    @model_validator(mode="after")
    def _validate_chronology(self) -> "DropInHistorical":
        nav = date.fromisoformat(self.navigation_start_date)
        frz = date.fromisoformat(self.freeze_up_date)
        win = date.fromisoformat(self.winter_road_open_date)
        if frz < nav:
            raise ValueError("freeze_up_date не может быть раньше navigation_start_date")
        if win < frz:
            raise ValueError("winter_road_open_date не может быть раньше freeze_up_date")
        return self


class DropInNode(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=2, max_length=200)
    river: str = Field(min_length=1, max_length=120)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    hydropost_status: str = Field(default="LIVE_ALLRIVERS")
    normal_depth_cm: int = Field(gt=20, le=2500)
    fact_2026_min_depth_cm: int = Field(gt=10, le=2500)
    limiting_shoal: str = Field(min_length=2, max_length=200)
    population: int = Field(default=2500, ge=0)
    demand_cat1_tons: float = Field(ge=0.0)
    demand_cat2_tons: float = Field(ge=0.0)
    delivered_fact_tons: float | None = Field(default=None, ge=0.0)
    delivered_fact_cat1_tons: float | None = Field(default=None, ge=0.0)
    delivered_fact_cat2_tons: float | None = Field(default=None, ge=0.0)
    dead_gap_days: int = Field(default=88, ge=7, le=260)
    logistics_cutoff_gap_days: int | None = Field(default=None, ge=7, le=300)
    river_transit_days: int = Field(default=10, ge=1, le=90)
    lighterage_transit_days: int = Field(default=14, ge=1, le=90)
    is_estuary_bar: bool = Field(default=False)
    storm_surge_cm: int = Field(default=0, ge=0, le=100)
    provenance: Provenance = "ASSUMPTION"

    @model_validator(mode="after")
    def _validate_node_physics(self) -> "DropInNode":
        for val in (self.lat, self.lon, self.demand_cat1_tons, self.demand_cat2_tons):
            if not math.isfinite(float(val)):
                raise ValueError(f"Узел '{self.id}': числовые поля должны быть конечными")
        if self.demand_cat1_tons + self.demand_cat2_tons <= 0.0:
            raise ValueError(f"Узел '{self.id}': суммарный спрос (cat1 + cat2) должен быть > 0")
        return self


class DropInFleetItem(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    type: Literal["RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"]
    name: str = Field(min_length=2, max_length=200)
    capacity_tons: float = Field(gt=0.0)
    draft_empty_cm: int = Field(default=0, ge=0, le=1500)
    draft_hull_cm: int | None = Field(default=None, ge=0, le=1500)
    draft_loaded_cm: int = Field(default=0, ge=0, le=1500)
    tariff_rub_per_ton: float = Field(gt=0.0)
    cost_per_flight_rub: float | None = Field(default=None, gt=0.0)
    max_daily_flights: int | None = Field(default=None, ge=1, le=50)
    max_seasonal_capacity_tons: float | None = Field(default=None, gt=0.0)
    provenance: Provenance = "ASSUMPTION"

    @model_validator(mode="after")
    def _validate_fleet_item(self) -> "DropInFleetItem":
        if not math.isfinite(float(self.capacity_tons)) or not math.isfinite(float(self.tariff_rub_per_ton)):
            raise ValueError(f"Флот '{self.type}': capacity_tons и tariff_rub_per_ton должны быть конечными")
        if self.type in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            if self.draft_loaded_cm <= 0:
                raise ValueError(f"Флот '{self.type}' требует положительную осадку draft_loaded_cm > 0")
            if self.draft_loaded_cm <= self.draft_empty_cm:
                raise ValueError(
                    f"Флот '{self.type}': осадка в грузу draft_loaded_cm ({self.draft_loaded_cm}) "
                    f"должна превышать порожнюю draft_empty_cm ({self.draft_empty_cm})"
                )
            if self.draft_hull_cm is not None and self.draft_hull_cm <= self.draft_empty_cm:
                raise ValueError(
                    f"Флот '{self.type}': осадка корпуса draft_hull_cm ({self.draft_hull_cm}) "
                    f"должна превышать порожнюю draft_empty_cm ({self.draft_empty_cm})"
                )
        return self


class DropInGeoGeometry(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    type: str
    coordinates: list[float] | list[list[float]] | list[list[list[float]]]

    @field_validator("coordinates")
    @classmethod
    def _validate_finite_coordinates(cls, val: Any) -> Any:
        _assert_finite_nested(val, "geojson.geometry.coordinates")
        return val


class DropInGeoFeature(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    type: Literal["Feature"] = "Feature"
    properties: dict[str, str | int | float | bool | None]
    geometry: DropInGeoGeometry

    @field_validator("properties")
    @classmethod
    def _validate_finite_properties(cls, val: dict[str, Any]) -> dict[str, Any]:
        _assert_finite_nested(val, "geojson.feature.properties")
        return val


class DropInGeoFeatureCollection(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    type: Literal["FeatureCollection"] = "FeatureCollection"
    name: str | None = None
    features: list[DropInGeoFeature]


class DropInRegionPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    region_id: str = Field(
        min_length=2,
        max_length=64,
        description="Уникальный идентификатор бассейна (латиница, цифры, '_' или '-')",
    )
    name: str = Field(min_length=2, max_length=220)
    short_name: str | None = Field(default=None, max_length=120)
    year: int = Field(default=2026, ge=2020, le=2040)
    rivers: list[str] | None = None
    center: DropInCenter | None = None
    planned_tons: float | None = Field(default=None, gt=0.0)
    delivered_fact_tons: float | None = Field(default=None, ge=0.0)
    fact_completion_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    sentinel_available: bool = Field(default=False)
    provenance: Provenance = "ASSUMPTION"
    carrier: DropInCarrier | None = None
    navigation_constraints: DropInNavConstraints | None = None
    historical_2026: DropInHistorical | None = None
    nodes: list[DropInNode] = Field(min_length=1, max_length=25)
    fleet: list[DropInFleetItem] = Field(min_length=4, max_length=12)
    hydrology_series: list[HydrologySeriesPoint] | None = None
    geojson: DropInGeoFeatureCollection | None = None

    @field_validator("region_id")
    @classmethod
    def _validate_region_id(cls, val: str) -> str:
        s = val.strip()
        if not _REGION_ID_RE.fullmatch(s):
            raise ValueError(
                "region_id должен содержать 2..64 символа латиницы/цифр/подчёркиваний/дефисов"
            )
        return s

    @model_validator(mode="after")
    def _validate_region_structure(self) -> "DropInRegionPayload":
        node_ids = [n.id for n in self.nodes]
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("Идентификаторы узлов nodes[].id должны быть уникальными")
        fleet_types = {f.type for f in self.fleet}
        missing = [t for t in REQUIRED_FLEET_TYPES if t not in fleet_types]
        if missing:
            raise ValueError(f"В fleet отсутствуют обязательные виды транспорта: {', '.join(missing)}")
        _assert_finite_nested(self.model_dump(), "dropin_region")
        return self


class DropInDeleteResponse(BaseModel):
    region_id: str
    removed: bool
    remaining_dynamic_regions: list[str] = Field(default_factory=list)


def build_geojson_for_region(region: dict[str, Any]) -> dict[str, Any]:
    """Generate a valid offline RFC 7946 FeatureCollection from any region config."""
    rid = str(region["region_id"])
    nodes = list(region.get("nodes", []))
    features: list[dict[str, Any]] = []

    # Group nodes by river to construct river corridors (LineStrings)
    by_river: dict[str, list[dict[str, Any]]] = {}
    for nd in nodes:
        rv = str(nd.get("river", "Река"))
        by_river.setdefault(rv, []).append(nd)

    for idx, (river_name, rv_nodes) in enumerate(by_river.items()):
        ordered = sorted(rv_nodes, key=lambda n: (float(n["lat"]), float(n["lon"])))
        coords = [[float(n["lon"]), float(n["lat"])] for n in ordered]
        if len(coords) == 1:
            lon0, lat0 = coords[0]
            lon_lo = round(max(-180.0, lon0 - 0.8), 4)
            lon_hi = round(min(180.0, lon0 + 0.8), 4)
            lat_lo = round(max(-90.0, lat0 - 0.35), 4)
            lat_hi = round(min(90.0, lat0 + 0.35), 4)
            coords = [[lon_lo, lat_lo], coords[0], [lon_hi, lat_hi]]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": f"river_{rid}_{idx}",
                    "name": f"р. {river_name}" if not river_name.lower().startswith("р.") else river_name,
                    "kind": "river",
                    "risk": "HIGH",
                    "completion_2026_pct": round(float(region.get("fact_completion_pct", 72.0)), 1),
                    "provenance": str(region.get("provenance", "ASSUMPTION")),
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": coords,
                },
            }
        )

    for nd in nodes:
        shoal = str(nd.get("limiting_shoal", ""))
        is_bar = bool(nd.get("is_estuary_bar")) or ("бар" in shoal.lower())
        norm_d = int(nd.get("normal_depth_cm", 260))
        min_d = int(nd.get("fact_2026_min_depth_cm", 170))
        risk = "CRITICAL" if min_d <= norm_d * 0.68 else "HIGH"
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": str(nd["id"]),
                    "name": str(nd["name"]),
                    "river": str(nd["river"]),
                    "kind": "bar" if is_bar else "shoal",
                    "guaranteed_depth_cm": norm_d,
                    "fact_min_depth_cm": min_d,
                    "limiting_shoal": shoal,
                    "note": f"{shoal}: норма {norm_d} см, межень {min_d} см",
                    "risk": risk,
                    "provenance": str(nd.get("provenance", "ASSUMPTION")),
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(nd["lon"]), float(nd["lat"])],
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "name": f"{rid}_auto_geo",
        "features": features,
    }


def normalize_dropin_region(
    payload: DropInRegionPayload,
    builtin_region_ids: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize validated DropInRegionPayload into solver-ready region dict + GeoJSON."""
    rid = payload.region_id
    if rid in builtin_region_ids:
        raise ValueError(
            f"Нельзя перезаписывать встроенный эталонный регион '{rid}'. Укажите новый region_id."
        )

    # Normalize nodes and fill optional delivered_fact breakdowns deterministically
    nodes_out: list[dict[str, Any]] = []
    sum_demand = 0.0
    sum_delivered = 0.0
    for nd in payload.nodes:
        c1 = round(float(nd.demand_cat1_tons), 1)
        c2 = round(float(nd.demand_cat2_tons), 1)
        tot_d = c1 + c2
        sum_demand += tot_d
        if nd.delivered_fact_tons is not None:
            deliv = min(tot_d, round(float(nd.delivered_fact_tons), 1))
        else:
            deliv = round(tot_d * 0.72, 1)

        if nd.delivered_fact_cat1_tons is not None and nd.delivered_fact_cat2_tons is not None:
            dc1 = min(c1, round(float(nd.delivered_fact_cat1_tons), 1))
            dc2 = min(c2, round(float(nd.delivered_fact_cat2_tons), 1))
            deliv = round(dc1 + dc2, 1)
        else:
            ratio = (deliv / tot_d) if tot_d > 0 else 0.0
            dc1 = round(c1 * ratio, 1)
            dc2 = round(deliv - dc1, 1)
        sum_delivered += deliv

        n_dict = nd.model_dump()
        n_dict["demand_cat1_tons"] = c1
        n_dict["demand_cat2_tons"] = c2
        n_dict["delivered_fact_tons"] = deliv
        n_dict["delivered_fact_cat1_tons"] = dc1
        n_dict["delivered_fact_cat2_tons"] = dc2
        if n_dict.get("logistics_cutoff_gap_days") is None:
            n_dict["logistics_cutoff_gap_days"] = int(nd.dead_gap_days) + 45
        nodes_out.append(n_dict)

    planned_tons = round(sum_demand, 1)
    delivered_fact_tons = round(sum_delivered, 1)
    fact_pct = round((delivered_fact_tons / planned_tons) * 100.0, 1) if planned_tons > 0 else 0.0
    shortfall_tons = round(max(0.0, planned_tons - delivered_fact_tons), 1)

    rivers = list(dict.fromkeys(payload.rivers)) if payload.rivers else list(
        dict.fromkeys(n["river"] for n in nodes_out)
    )
    if payload.center is not None:
        center = payload.center.model_dump()
    else:
        avg_lat = round(sum(n["lat"] for n in nodes_out) / len(nodes_out), 2)
        avg_lon = round(sum(n["lon"] for n in nodes_out) / len(nodes_out), 2)
        center = {"lat": avg_lat, "lon": avg_lon, "zoom": 5.0}

    ukc = payload.navigation_constraints.under_keel_clearance_cm if payload.navigation_constraints else 15
    fleet_out: list[dict[str, Any]] = []
    avia_cap = 4.0
    for f in payload.fleet:
        fd = f.model_dump(exclude_none=True)
        if f.type in ("RIVER_STANDARD", "LIGHTERAGE_BARGE"):
            if "draft_hull_cm" not in fd:
                fd["draft_hull_cm"] = max(20, int(f.draft_loaded_cm) - ukc)
            if int(fd.get("draft_empty_cm", 0)) <= 0:
                fd["draft_empty_cm"] = max(45, int(f.draft_loaded_cm * 0.5))
        if f.type == "LIGHTERAGE_BARGE" and "max_seasonal_capacity_tons" not in fd:
            fd["max_seasonal_capacity_tons"] = round(max(3000.0, shortfall_tons * 0.65), 1)
        if f.type == "AVIATION_AN26":
            avia_cap = max(0.5, float(f.capacity_tons))
            if "cost_per_flight_rub" not in fd:
                fd["cost_per_flight_rub"] = round(float(f.tariff_rub_per_ton) * avia_cap, 0)
            if "max_daily_flights" not in fd:
                fd["max_daily_flights"] = 4
        fleet_out.append(fd)

    carrier_dict = (
        payload.carrier.model_dump(exclude_none=True)
        if payload.carrier is not None
        else DropInCarrier(name=f"Региональное речное пароходство ({rivers[0]})").model_dump(exclude_none=True)
    )
    nav_dict = (
        payload.navigation_constraints.model_dump()
        if payload.navigation_constraints is not None
        else DropInNavConstraints().model_dump()
    )
    hist_model = payload.historical_2026 or DropInHistorical()
    hist_dict = hist_model.model_dump()
    if hist_dict.get("climate_dead_gap_days") is None:
        hist_dict["climate_dead_gap_days"] = int(hist_dict["dead_gap_days"])
    if hist_dict.get("logistics_cutoff_gap_days") is None:
        hist_dict["logistics_cutoff_gap_days"] = int(hist_dict["dead_gap_days"]) + 45
    if hist_dict.get("fact_shortfall_tons") is None:
        hist_dict["fact_shortfall_tons"] = shortfall_tons
    if hist_dict.get("fact_emergency_aviation_tons") is None:
        hist_dict["fact_emergency_aviation_tons"] = round(max(40.0, shortfall_tons * 0.015), 1)
    if hist_dict.get("fact_emergency_aviation_flights") is None:
        hist_dict["fact_emergency_aviation_flights"] = max(
            1, int(math.ceil(float(hist_dict["fact_emergency_aviation_tons"]) / avia_cap))
        )
    if hist_dict.get("fact_emergency_winter_road_tons") is None:
        hist_dict["fact_emergency_winter_road_tons"] = round(
            max(0.0, float(hist_dict["fact_shortfall_tons"]) - float(hist_dict["fact_emergency_aviation_tons"])),
            1,
        )

    short_name = (payload.short_name or payload.name)[:80]
    region_dict: dict[str, Any] = {
        "region_id": rid,
        "name": payload.name.strip(),
        "short_name": short_name.strip(),
        "year": int(payload.year),
        "rivers": rivers,
        "center": center,
        "planned_tons": planned_tons,
        "delivered_fact_tons": delivered_fact_tons,
        "fact_completion_pct": fact_pct,
        "sentinel_available": bool(payload.sentinel_available),
        "provenance": payload.provenance,
        "carrier": carrier_dict,
        "navigation_constraints": nav_dict,
        "historical_2026": hist_dict,
        "nodes": nodes_out,
        "fleet": fleet_out,
        "is_dynamic": True,
    }
    if payload.hydrology_series:
        region_dict["hydrology_series"] = [pt.model_dump() for pt in payload.hydrology_series]

    if payload.geojson is not None:
        geojson_dict = payload.geojson.model_dump()
    else:
        geojson_dict = build_geojson_for_region(region_dict)

    return region_dict, geojson_dict


def register_dynamic_region(region: dict[str, Any], geojson: dict[str, Any]) -> None:
    rid = str(region["region_id"])
    with _REGISTRY_LOCK:
        _DYNAMIC_REGIONS[rid] = copy.deepcopy(region)
        _DYNAMIC_GEOJSON[rid] = copy.deepcopy(geojson)
        _DYNAMIC_SENSITIVITY_CACHE.pop(rid, None)


def unregister_dynamic_region(region_id: str) -> bool:
    with _REGISTRY_LOCK:
        existed = region_id in _DYNAMIC_REGIONS
        _DYNAMIC_REGIONS.pop(region_id, None)
        _DYNAMIC_GEOJSON.pop(region_id, None)
        _DYNAMIC_SENSITIVITY_CACHE.pop(region_id, None)
        return existed


def clear_dynamic_regions() -> None:
    with _REGISTRY_LOCK:
        _DYNAMIC_REGIONS.clear()
        _DYNAMIC_GEOJSON.clear()
        _DYNAMIC_SENSITIVITY_CACHE.clear()


def get_dynamic_regions() -> dict[str, dict[str, Any]]:
    with _REGISTRY_LOCK:
        return {k: v for k, v in _DYNAMIC_REGIONS.items()}


def get_dynamic_region(region_id: str) -> dict[str, Any] | None:
    with _REGISTRY_LOCK:
        return _DYNAMIC_REGIONS.get(region_id)


def get_dynamic_geojson(region_id: str) -> dict[str, Any] | None:
    with _REGISTRY_LOCK:
        geo = _DYNAMIC_GEOJSON.get(region_id)
        return copy.deepcopy(geo) if geo is not None else None


def is_dynamic_region(region_id: str) -> bool:
    with _REGISTRY_LOCK:
        return region_id in _DYNAMIC_REGIONS


def list_dynamic_region_ids() -> list[str]:
    with _REGISTRY_LOCK:
        return sorted(_DYNAMIC_REGIONS.keys())


def get_cached_dynamic_sensitivity(region_id: str) -> dict[str, Any] | None:
    with _REGISTRY_LOCK:
        val = _DYNAMIC_SENSITIVITY_CACHE.get(region_id)
        return copy.deepcopy(val) if val is not None else None


def set_cached_dynamic_sensitivity(region_id: str, payload: dict[str, Any]) -> None:
    with _REGISTRY_LOCK:
        _DYNAMIC_SENSITIVITY_CACHE[region_id] = copy.deepcopy(payload)


def build_kolyma_2026_template() -> dict[str, Any]:
    """Return a realistic, physically accurate synthetic JSON template for Kolyma basin (kolyma_2026)."""
    template: dict[str, Any] = {
        "region_id": "kolyma_2026",
        "name": "Республика Саха (Якутия) — Колымский бассейн (Зырянка / Черский)",
        "short_name": "Колыма (Зырянка / Черский)",
        "year": 2026,
        "rivers": ["Колыма"],
        "center": {"lat": 67.4, "lon": 155.5, "zoom": 5.0},
        "planned_tons": 90000.0,
        "delivered_fact_tons": 65000.0,
        "fact_completion_pct": 72.2,
        "sentinel_available": False,
        "provenance": "ASSUMPTION",
        "carrier": {
            "name": "АО «Колымская судоходная компания» (синтетический профиль)",
            "daily_operating_cost_rub": 230000,
            "demurrage_rate_rub_per_day": 230000,
            "total_arctic_fleet_vessels": 42,
            "affected_vessels_count": 18,
            "base_load_factor_pct": 84.0,
            "lighterage_load_factor_pct": 63.0,
            "notes_ru": "Синтетический профиль 3-го арктического бассейна (р. Колыма: Зырянка — Среднеколымск — Черский / Зелёный Мыс) для демонстрации подключения нового региона без правки кода.",
            "provenance": "ASSUMPTION",
        },
        "navigation_constraints": {
            "under_keel_clearance_cm": 15,
            "accelerate_cost_premium_pct": 14.0,
            "cat1_perishable_aviation_share": 0.024,
            "calm_navigation_recovery_share": 0.65,
            "unmet_cat2_penalty_rub_per_ton": 120000.0,
            "provenance": "ASSUMPTION",
        },
        "historical_2026": {
            "summary": "Колымский бассейн (Зырянка — Среднеколымск — Черский): позднелетняя межень на Зырянском перекате и сгонное обмеление бара р. Колыма ограничивают стандартные суда класса «река-море» и требуют раннего ускорения речных рейсов и мелкосидящей паузки.",
            "navigation_start_date": "2026-06-08",
            "disruption_type": "summer_low_water",
            "disruption_date": "2026-08-18",
            "disruption_label_ru": "Межень на перекате Колымский / Зырянка и баре Колымы",
            "storm_date": None,
            "freeze_up_date": "2026-10-08",
            "winter_road_open_date": "2027-01-05",
            "dead_gap_days": 89,
            "climate_dead_gap_days": 89,
            "logistics_cutoff_gap_days": 140,
            "fact_shortfall_tons": 25000.0,
            "fact_emergency_aviation_tons": 280.0,
            "fact_emergency_aviation_flights": 70,
            "fact_emergency_winter_road_tons": 24720.0,
            "provenance_notes": "Синтетическая модель Колымского бассейна (ASSUMPTION) на основе открытой географии портов Зырянка, Среднеколымск, Черский / Зелёный Мыс.",
        },
        "nodes": [
            {
                "id": "kolyma_zyryanka",
                "name": "п. Зырянка (верхняя Колыма, угольный терминал)",
                "river": "Колыма",
                "lat": 65.74,
                "lon": 150.89,
                "hydropost_status": "LIVE_ALLRIVERS",
                "normal_depth_cm": 280,
                "fact_2026_min_depth_cm": 180,
                "limiting_shoal": "Перекат Колымский / Зырянка",
                "population": 2650,
                "demand_cat1_tons": 24000.0,
                "demand_cat2_tons": 10000.0,
                "delivered_fact_tons": 24500.0,
                "delivered_fact_cat1_tons": 18000.0,
                "delivered_fact_cat2_tons": 6500.0,
                "dead_gap_days": 89,
                "logistics_cutoff_gap_days": 140,
                "river_transit_days": 10,
                "lighterage_transit_days": 14,
                "is_estuary_bar": False,
                "storm_surge_cm": 0,
                "provenance": "ASSUMPTION",
            },
            {
                "id": "kolyma_srednekolymsk",
                "name": "г. Среднеколымск (средняя Колыма)",
                "river": "Колыма",
                "lat": 67.46,
                "lon": 153.71,
                "hydropost_status": "LIVE_ALLRIVERS",
                "normal_depth_cm": 270,
                "fact_2026_min_depth_cm": 172,
                "limiting_shoal": "Перекат Среднеколымский",
                "population": 3100,
                "demand_cat1_tons": 16000.0,
                "demand_cat2_tons": 8000.0,
                "delivered_fact_tons": 17200.0,
                "delivered_fact_cat1_tons": 12000.0,
                "delivered_fact_cat2_tons": 5200.0,
                "dead_gap_days": 89,
                "logistics_cutoff_gap_days": 140,
                "river_transit_days": 11,
                "lighterage_transit_days": 15,
                "is_estuary_bar": False,
                "storm_surge_cm": 0,
                "provenance": "ASSUMPTION",
            },
            {
                "id": "kolyma_chersky",
                "name": "п. Черский / Зелёный Мыс (нижняя Колыма)",
                "river": "Колыма",
                "lat": 68.75,
                "lon": 161.33,
                "hydropost_status": "LIVE_ALLRIVERS",
                "normal_depth_cm": 295,
                "fact_2026_min_depth_cm": 190,
                "limiting_shoal": "Бар р. Колыма / Прорва",
                "population": 2640,
                "demand_cat1_tons": 20000.0,
                "demand_cat2_tons": 12000.0,
                "delivered_fact_tons": 23300.0,
                "delivered_fact_cat1_tons": 15000.0,
                "delivered_fact_cat2_tons": 8300.0,
                "dead_gap_days": 89,
                "logistics_cutoff_gap_days": 140,
                "river_transit_days": 9,
                "lighterage_transit_days": 13,
                "is_estuary_bar": True,
                "storm_surge_cm": 18,
                "provenance": "ASSUMPTION",
            },
        ],
        "fleet": [
            {
                "type": "RIVER_STANDARD",
                "name": "Сухогруз/танкер Колымы (проходная осадка 255 см вкл. УКЦ 15 см)",
                "capacity_tons": 1500.0,
                "draft_empty_cm": 115,
                "draft_hull_cm": 240,
                "draft_loaded_cm": 255,
                "tariff_rub_per_ton": 19500.0,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "LIGHTERAGE_BARGE",
                "name": "Мелкосидящая баржа Колымы (проходная осадка ≤ 155 см вкл. УКЦ 15 см)",
                "capacity_tons": 650.0,
                "draft_empty_cm": 80,
                "draft_hull_cm": 140,
                "draft_loaded_cm": 155,
                "tariff_rub_per_ton": 37000.0,
                "max_seasonal_capacity_tons": 16000.0,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "WINTER_ROAD",
                "name": "Колымский автозимник «Арктика» (с 5 января)",
                "capacity_tons": 25.0,
                "draft_empty_cm": 0,
                "draft_loaded_cm": 0,
                "tariff_rub_per_ton": 48000.0,
                "provenance": "ASSUMPTION",
            },
            {
                "type": "AVIATION_AN26",
                "name": "Авиамост Ан-26 (4 т/рейс, 1,75 млн ₽/рейс)",
                "capacity_tons": 4.0,
                "cost_per_flight_rub": 1750000.0,
                "max_daily_flights": 4,
                "draft_empty_cm": 0,
                "draft_loaded_cm": 0,
                "tariff_rub_per_ton": 437500.0,
                "provenance": "ASSUMPTION",
            },
        ],
        "hydrology_series": [
            {"period": "Июн", "depth_cm": 285.0, "discharge_m3s": 6200.0, "water_temp_c": 7.5},
            {"period": "Июл", "depth_cm": 258.0, "discharge_m3s": 4650.0, "water_temp_c": 13.2},
            {"period": "Авг (1-15)", "depth_cm": 218.0, "discharge_m3s": 2850.0, "water_temp_c": 11.8},
            {"period": "Авг (16-31)", "depth_cm": 186.0, "discharge_m3s": 1920.0, "water_temp_c": 8.6},
            {"period": "Сен (1-15)", "depth_cm": 176.0, "discharge_m3s": 1640.0, "water_temp_c": 4.1},
            {"period": "Окт (лёд)", "depth_cm": 168.0, "discharge_m3s": 1280.0, "water_temp_c": 0.4},
        ],
        "geojson": {
            "type": "FeatureCollection",
            "name": "kolyma_basin_2026",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "id": "river_kolyma",
                        "name": "р. Колыма",
                        "kind": "river",
                        "risk": "HIGH",
                        "completion_2026_pct": 72.2,
                        "provenance": "ASSUMPTION",
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [150.89, 65.74],
                            [152.15, 66.55],
                            [153.71, 67.46],
                            [156.9, 68.18],
                            [159.8, 68.55],
                            [161.33, 68.75],
                            [161.45, 69.52],
                        ],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {
                        "id": "kolyma_zyryanka",
                        "name": "п. Зырянка (Перекат Колымский)",
                        "river": "Колыма",
                        "kind": "shoal",
                        "guaranteed_depth_cm": 280,
                        "fact_min_depth_cm": 180,
                        "note": "Перекат Колымский / Зырянка — верхнеколымский лимитирующий участок",
                        "risk": "HIGH",
                        "provenance": "ASSUMPTION",
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [150.89, 65.74],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {
                        "id": "kolyma_srednekolymsk",
                        "name": "г. Среднеколымск",
                        "river": "Колыма",
                        "kind": "settlement",
                        "guaranteed_depth_cm": 270,
                        "fact_min_depth_cm": 172,
                        "note": "Перекат Среднеколымский — минимальная глубина в летнюю межень 172 см",
                        "risk": "CRITICAL",
                        "provenance": "ASSUMPTION",
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [153.71, 67.46],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {
                        "id": "kolyma_chersky",
                        "name": "п. Черский / Зелёный Мыс (Бар р. Колыма)",
                        "river": "Колыма",
                        "kind": "bar",
                        "guaranteed_depth_cm": 295,
                        "fact_min_depth_cm": 190,
                        "note": "Бар р. Колыма / Прорва — устьевой перекат с ветровым сгоном до −18 см",
                        "risk": "HIGH",
                        "provenance": "ASSUMPTION",
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [161.33, 68.75],
                    },
                },
            ],
        },
    }
    return template
