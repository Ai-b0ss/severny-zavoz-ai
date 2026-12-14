from __future__ import annotations

import os

# Pin native BLAS/OpenMP worker pools before importing sklearn/scipy/ml so
# concurrent FastAPI AnyIO worker threads do not oversubscribe CPU cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import mimetypes

# Minimal Linux containers (e.g. python:3.11-slim) lack /etc/mime.types;
# register .webp and .geojson explicitly so StaticFiles never serves tiles as text/plain.
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("application/geo+json", ".geojson")
import re
import threading
import time
from collections import OrderedDict
from datetime import date, datetime, timezone
from decimal import InvalidOperation
from pathlib import Path

def _load_local_dotenv() -> None:
    """Load local gitignored .env into os.environ (skipped under pytest for deterministic offline tests)."""
    import sys as _sys
    if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in _sys.modules:
        return
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v:
                os.environ.setdefault(k, v)
    except OSError:
        pass


_load_local_dotenv()

from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend.dropin_region import (
    DropInDeleteResponse,
    DropInRegionPayload,
    build_kolyma_2026_template,
    get_cached_dynamic_sensitivity,
    get_dynamic_geojson,
    get_dynamic_regions,
    list_dynamic_region_ids,
    normalize_dropin_region,
    register_dynamic_region,
    set_cached_dynamic_sensitivity,
    unregister_dynamic_region,
)
from backend.stress_test import (
    RegionStressTestRequest,
    StressTestRequest,
    StressTestResponse,
    invalidate_stress_caches,
    run_stress_test,
)
from backend.whatif_agent import WhatIfAgentRequest, WhatIfAgentResponse, run_whatif_agent
from ml.forecast_model import (
    ALERT_THRESHOLD,
    BUNDLE_PATH as ML_BUNDLE_PATH,
    METRICS_REPORT_PATH as ML_METRICS_PATH,
    build_region_forecast,
)
from solver.models import (
    CorporateFleetMetrics,
    CounterfactualImpact,
    CounterfactualReport,
    HitlRiskTier,
    NodeRiskProfile,
    ParetoStrategy,
    Provenance,
    RejectedMeasure,
    RerouteAction,
    ReroutePlan,
    RerouteRequest,
    RerouteSummary,
    RobustnessSummary,
    ShadowPriceItem,
    Slo411fzStatus,
    SolverDiagnostics,
    to_dict,
)
from solver.optimizer import (
    _decision_date as _solver_decision_date,
    compare_2026_retrospective,
    compute_counterfactuals,
    compute_hitl_quote,
    compute_objective_portfolio,
    compute_pareto_portfolio,
    compute_plan_sha256,
    objective_portfolio_strategies,
    solve_reroute,
)
from solver.models import Objective
from backend.ops import bootstrap as ops_bootstrap
from backend.ops.common import OpsError, active_model_version as _ops_model_version, data_version as _ops_data_version
from backend.ops.db import (
    StorageUnavailable,
    database_url as _ops_database_url,
    is_available as _ops_db_available,
    truncate_all_for_tests,
)
from backend.ops.hitl import commit_quote as _ops_commit_quote, create_quote as _ops_create_quote
from backend.ops import store as ops_store

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "regions_2026.json"
PRECOMPUTED_PATH = ROOT_DIR / "data" / "precomputed_2026.json"
SCRUBBER_PATH = ROOT_DIR / "data" / "forecast_scrubber_2026.json"
SENSITIVITY_PATH = ROOT_DIR / "data" / "sensitivity_grid_2026.json"
SENTINEL_EVENKIA_DATA_PATH = ROOT_DIR / "data" / "sentinel_evenkia_2026.json"
SENTINEL_EVENKIA_IMAGE_PATH = ROOT_DIR / "docs" / "assets" / "sentinel_evenkia_compare.png"
GEO_DIR = ROOT_DIR / "data" / "geo"
FRONTEND_DIR = ROOT_DIR / "frontend"

SeasonFilter = Literal["all", "navigation", "dead_gap", "winter", "winter_road"]

SEASON_SPECS: dict[str, dict[str, Any]] = {
    "all": {
        "label_ru": "Весь цикл завоза",
        "periods": None,
        "measure_types": None,
        "geo_kinds": None,
        "corridor_kinds": ["river", "smp", "winter_road", "aviation"],
    },
    "navigation": {
        "label_ru": "Речная навигация",
        "periods": {
            "Июн",
            "Июл",
            "Авг (1-15)",
            "Авг (16-31)",
            "Сен (1-15)",
            "Авг (нач.)",
            "Авг (шторм)",
            "Сен",
        },
        "measure_types": {"ACCELERATE_RIVER", "PARTIAL_LOAD", "LIGHTERAGE", "REALLOCATE_VESSEL"},
        "geo_kinds": {"river", "port", "bar", "shoal", "settlement"},
        "corridor_kinds": ["river", "smp"],
    },
    "dead_gap": {
        "label_ru": "Мёртвый зазор",
        "periods": {
            "Авг (16-31)",
            "Сен (1-15)",
            "Прогноз (14 сут)",
            "Авг (шторм)",
            "Сен",
            "Окт (лёд)",
        },
        "measure_types": {"AVIATION_LAST_RESORT", "LIGHTERAGE"},
        "geo_kinds": {"bar", "shoal", "settlement"},
        "corridor_kinds": ["aviation"],
    },
    "winter": {
        "label_ru": "Автозимник",
        "periods": {"Сен (1-15)", "Прогноз (14 сут)", "Сен", "Окт (лёд)"},
        "measure_types": {"WINTER_ROAD"},
        "geo_kinds": {"port", "settlement"},
        "corridor_kinds": ["winter_road"],
    },
    "winter_road": {
        "label_ru": "Автозимник",
        "periods": {"Сен (1-15)", "Прогноз (14 сут)", "Сен", "Окт (лёд)"},
        "measure_types": {"WINTER_ROAD"},
        "geo_kinds": {"port", "settlement"},
        "corridor_kinds": ["winter_road"],
    },
}

CONTRACT_VERSION = "2.0.0"
VALID_PROVENANCE = {"FACT_2026", "MODEL", "ASSUMPTION"}
VALID_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
VALID_MEASURE_TYPES = {
    "ACCELERATE_RIVER",
    "PARTIAL_LOAD",
    "LIGHTERAGE",
    "REALLOCATE_VESSEL",
    "WINTER_ROAD",
    "AVIATION_LAST_RESORT",
    "UNMET_DEMAND",
    "DEFERRED",
}
RIVER_MEASURE_TYPES = {"ACCELERATE_RIVER", "PARTIAL_LOAD", "LIGHTERAGE", "REALLOCATE_VESSEL"}

CSV_EXPORT_COLUMNS: list[str] = [
    "region_id",
    "node_name",
    "river",
    "measure_type",
    "cargo_category_411fz",
    "tons",
    "cost_mln_rub",
    "lead_time_days",
    "physical_depth_cm",
    "required_draft_cm",
    "provenance",
    "explanation_ru",
]

GEO_FILE_BY_REGION: dict[str, str] = {
    "yakutia_2026": "yakutia.geojson",
    "evenkia_2026": "evenkia.geojson",
}

SHOALS_SAR_FILE_BY_REGION: dict[str, str] = {
    "yakutia_2026": "yakutia_shoals_sar.geojson",
    "evenkia_2026": "evenkia_shoals_sar.geojson",
}

APPLICABILITY_BOUNDARIES_TITLE_RU = "Границы применимости (что расчёт НЕ доказывает)"

APPLICABILITY_BOUNDARIES_RU: list[str] = [
    "Модель не предсказывает внезапные экстремальные штормы (>35 м/с) и локальные ледовые заторы за горизонтом 14 суток без обновления метеоансамблей.",
    "Оптимизатор HiGHS MILP оперирует агрегированной суточной динамикой перекатов и не заменяет лоцманскую проводку и фактический промер глубин ГБУ «Администрация бассейна».",
    "Экономические оценки (тарифы, себестоимость простоя флота К1 и бюджетный эффект К2) зависят от входных контрактов и имеют тег ASSUMPTION/MODEL до сверки с фактическими актами 2027 г.",
    "Система работает строго в режиме Read-Only Shadow Mode (fgis_write_back = false, pdn_152fz_processed = false): юридически значимое решение и ввод распоряжений во ФГИС остаются за диспетчером.",
]

PROVENANCE_LEGEND_RU: dict[str, str] = {
    "FACT_2026": "Верифицированный факт 2026 года (официальные сводки, Росгидромет, AllRivers, ГБУ).",
    "FACT_SENTINEL1_SAR": "Всепогодная радарная съёмка Sentinel-1 SAR RTC (VV/VH, 2-этапный локальный контраст).",
    "FACT_SENTINEL2_STAC": "Оптическая спутниковая съёмка Sentinel-2 L2A STAC (20 м, индекс открытой воды MNDWI).",
    "MODEL": "Детерминированный расчёт ML-прогноза (conformal p05/p02) или оптимизатора SciPy HiGHS MILP.",
    "ASSUMPTION": "Экспертное допущение / модельный тариф, подлежащий сверке с фактическими договорами 2027 г.",
}

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_MAX_ACTIONS_VALIDATE = 5000
_MAX_ERROR_DETAILS = 20

SHADOW_MODE_ROADMAP = [
    {
        "stage": "Этап 1 — Калибровка открытых данных",
        "period": "Май 2027",
        "mode": "Offline Calibration",
        "fgis_write": False,
        "pdn_152fz": False,
        "deliverable": (
            "Загрузка открытой гидрометео- и спутниковой базы (Open-Meteo Flood / GloFAS v4, ERA5, "
            "AllRivers, Sentinel-2 L2A STAC MNDWI 20 м) и сверка с планом завоза 411-ФЗ как внешняя "
            "оболочка, органично дополняющая существующую ФГИС «Северный завоз»."
        ),
        "kpi": "Walk-forward валидация прогноза: MAE и ROC-AUC лучше сезонного бейзлайна, conformal p05 ≥ 95%",
    },
    {
        "stage": "Этап 2 — Режим параллельного расчёта (советчик диспетчера / Shadow Mode)",
        "period": "Июнь – Сентябрь 2027",
        "mode": "Parallel Advisor / Read-Only Shadow Mode",
        "fgis_write": False,
        "pdn_152fz": False,
        "deliverable": (
            "Ежедневные прогнозы (06:00 UTC) и штабные пакеты JSON/CSV по откалиброванному триггеру "
            "P(срыва) ≥ 0.45 (уровень HIGH) + журнал решений диспетчера («Принято / Изменено / Отклонено») "
            "параллельно штатной работе без вмешательства во ФГИС. Раздельный учёт 2 кошельков: "
            "К1 (P&L перевозчика ПАО «ЛОРП» / АО «ЕРП» — себестоимость простоя флота) и К2 (бюджет региона / 411-ФЗ)."
        ),
        "kpi": "Прогноз на 1–14 сут, 0 посадок на мель, 100% исполнение 1-й категории 411-ФЗ",
    },
    {
        "stage": "Этап 3 — Фиксация эффекта, опция автозимников 2027–2028 и тиражирование",
        "period": "Октябрь 2027 – Март 2028",
        "mode": "Audit, Winter Roads & Scale",
        "fgis_write": False,
        "pdn_152fz": False,
        "deliverable": (
            "Акт сверки экономии по двум контурам: К1 (снижение себестоимости простоя флота ПАО «ЛОРП» / АО «ЕРП») "
            "и К2 (снижение аварийных авиарейсов Ан-26/Ми-8 и бюджета региона). "
            "Опция подключения контура автозимников 2027–2028 (прогноз ледостава и толщины льда по закону Стефана) "
            "и подключение новых бассейнов через JSON-конфигурацию без доработки кода."
        ),
        "kpi": "Подтверждённая экономия по К1 и К2, готовность к тиражированию на 2-й и 3-й регионы",
    },
    {
        "stage": "No-Go план (критерий выхода при неподтверждении гипотезы пилота)",
        "period": "Октябрь 2027 (Gate Review)",
        "mode": "Fail-Safe Exit / Zero Lock-In",
        "fgis_write": False,
        "pdn_152fz": False,
        "deliverable": (
            "Если по итогам навигации 2027 точность прогноза не превосходит сезонный бейзлайн (MAE/ROC-AUC) "
            "или подтверждённый эффект К1+К2 ниже порога окупаемости — пилот останавливается без капитальных "
            "затрат на интеграцию во ФГИС; исторические ряды и открытый контракт остаются у заказчика."
        ),
        "kpi": "Нулевой риск срыва навигации и нулевые невозвратные затраты на доработку ФГИС",
    },
]


# ---------------------------------------------------------------------------
# Custom Response Classes
# ---------------------------------------------------------------------------


class GeoJSONResponse(JSONResponse):
    media_type = "application/geo+json"


class CSVResponse(Response):
    media_type = "text/csv; charset=utf-8"


class PNGFileResponse(FileResponse):
    media_type = "image/png"


# ---------------------------------------------------------------------------
# Typed Pydantic Response Models (zero empty {} OpenAPI schemas)
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    regions_loaded: int = Field(ge=0)
    geo_files_ready: bool
    frontend_ready: bool
    ops_storage_ready: bool = False
    precomputed_loaded: bool = False
    precomputed_sha256: str | None = None
    precomputed_regions: list[str] = Field(default_factory=list)
    model_bundle_sha256: str | None = None
    applicability_boundaries_ru: list[str] = Field(default_factory=list)


class RegionCenter(BaseModel):
    lat: float = Field(allow_inf_nan=False)
    lon: float = Field(allow_inf_nan=False)
    zoom: float = Field(allow_inf_nan=False)


class RegionFleetItem(BaseModel):
    """Read-only fleet type catalog of a region (capacity straight from regions_2026.json)."""

    type: str
    name: str
    capacity_tons: float = Field(allow_inf_nan=False)
    max_seasonal_capacity_tons: float | None = Field(default=None, allow_inf_nan=False)
    draft_loaded_cm: float | None = Field(default=None, allow_inf_nan=False)
    provenance: Provenance


class RegionNodeCatalogItem(BaseModel):
    """Read-only settlement / delivery node catalog of a region (regions_2026.json)."""

    node_id: str
    name: str
    river: str
    population: int | None = None
    demand_cat1_tons: float | None = Field(default=None, allow_inf_nan=False)
    demand_cat2_tons: float | None = Field(default=None, allow_inf_nan=False)
    delivered_fact_tons: float | None = Field(default=None, allow_inf_nan=False)
    provenance: Provenance


class RegionListItem(BaseModel):
    region_id: str
    name: str
    short_name: str
    year: int
    rivers: list[str]
    center: RegionCenter
    planned_tons: float = Field(allow_inf_nan=False)
    delivered_fact_tons: float = Field(allow_inf_nan=False)
    fact_completion_pct: float = Field(allow_inf_nan=False)
    sentinel_available: bool = False
    total_arctic_fleet_vessels: int | None = None
    affected_vessels_count: int | None = None
    provenance: Provenance
    season_filter: SeasonFilter
    season_meta: dict[str, Any] | None = None
    is_dynamic: bool = False
    fleet: list[RegionFleetItem] = Field(default_factory=list)
    nodes: list[RegionNodeCatalogItem] = Field(default_factory=list)


class GeoGeometry(BaseModel):
    type: str
    coordinates: list[float] | list[list[float]] | list[list[list[float]]]


class GeoFeature(BaseModel):
    type: Literal["Feature"]
    properties: dict[str, str | int | float | bool | None]
    geometry: GeoGeometry


class GeoFeatureCollection(BaseModel):
    type: Literal["FeatureCollection"]
    name: str | None = None
    features: list[GeoFeature]
    season_filter: SeasonFilter = "all"
    season_meta: dict[str, Any] | None = None


class ForecastTimelinePoint(BaseModel):
    model_config = ConfigDict(extra="allow")

    period: str
    depth_cm: float = Field(allow_inf_nan=False)
    depth_p02_cm: float | None = Field(default=None, allow_inf_nan=False)
    depth_p05_cm: float | None = Field(default=None, allow_inf_nan=False)
    depth_p10_cm: float | None = Field(default=None, allow_inf_nan=False)
    depth_p50_cm: float | None = Field(default=None, allow_inf_nan=False)
    depth_p90_cm: float | None = Field(default=None, allow_inf_nan=False)


class SensorHealthInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: Literal[
        "LIVE_HYDROPOST",
        "ARCHIVED_USE_SENTINEL_AND_OPENMETEO",
        "DEGRADED_FLATLINE",
    ]
    data_health_score: int = Field(ge=0, le=100)
    flatline_detected: bool = False
    flatline_max_run_days: int = Field(default=0, ge=0)
    active_source_chain: list[str] = Field(default_factory=list)
    cusum_early_drop_signal: bool = False
    cusum_trigger_date: str | None = None
    cusum_drop_stat: float = Field(default=0.0, allow_inf_nan=False)
    cusum_rise_stat: float = Field(default=0.0, allow_inf_nan=False)
    summary_ru: str = ""
    provenance: Provenance = "MODEL"


class ForecastDayPoint(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: str
    h: int = Field(ge=1)
    depth_p50_cm: float = Field(ge=0.0)
    depth_p10_cm: float = Field(ge=0.0)
    depth_p05_cm: float = Field(ge=0.0)
    depth_p02_cm: float = Field(ge=0.0)
    depth_p01_cm: float = Field(ge=0.0)
    p_below_std_draft: float = Field(ge=0.0, le=1.0)
    p_below_lgt_draft: float = Field(ge=0.0, le=1.0)
    passable_std_at_p05: bool
    passable_lgt_at_p05: bool


class ForecastSegmentDayPoint(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: str
    h: int = Field(ge=1)
    discharge_p50_m3s: float | None = None
    depth_p50_cm: float = Field(ge=0.0)
    depth_p10_cm: float = Field(ge=0.0)
    depth_p05_cm: float = Field(ge=0.0)
    depth_p02_cm: float = Field(ge=0.0)
    depth_p01_cm: float = Field(ge=0.0)
    p_below_std_draft: float = Field(ge=0.0, le=1.0)
    p_below_lgt_draft: float = Field(ge=0.0, le=1.0)


class SegmentAnchor(BaseModel):
    date: str
    depth_cm: float = Field(ge=0.0)
    source: Provenance
    method: str | None = None
    age_days: int | None = Field(default=None, ge=0)


class SegmentRating(BaseModel):
    b: float
    h_ref_cm: float
    q_ref_m3s: float | None = None
    provenance: Provenance


class RouteSegmentForecast(BaseModel):
    model_config = ConfigDict(extra="allow")

    segment_id: str
    name_ru: str
    kind: str
    transit_offset_days: int = Field(ge=0)
    bulletin_section: str | None = None
    anchor: SegmentAnchor
    rating: SegmentRating
    days: list[ForecastSegmentDayPoint] = Field(default_factory=list)


class ForecastFreezeUp(BaseModel):
    model_config = ConfigDict(extra="allow")

    p10: str
    p50: str
    p90: str
    proxy: str
    source: str | None = None
    provenance: Provenance = "MODEL"


class ForecastScenario(BaseModel):
    water_drop_cm: int = Field(ge=0)
    provenance: Provenance = "ASSUMPTION"


class ForecastNode(BaseModel):
    model_config = ConfigDict(extra="allow")

    node_id: str
    node_name: str
    river: str
    lat: float = Field(allow_inf_nan=False)
    lon: float = Field(allow_inf_nan=False)
    limiting_shoal: str
    hydropost_status: str
    normal_depth_cm: int
    forecast_min_depth_cm: int
    forecast_depth_p10_cm: int | None = None
    forecast_depth_p90_cm: int | None = None
    forecast_depth_p05_cm: int | None = None
    forecast_depth_p02_cm: int | None = None
    depth_p05_cm: int | None = None
    depth_p02_cm: int | None = None
    forecast_min_discharge_m3s: float | None = Field(default=None, allow_inf_nan=False)
    forecast_discharge_p10_m3s: float | None = Field(default=None, allow_inf_nan=False)
    forecast_discharge_p90_m3s: float | None = Field(default=None, allow_inf_nan=False)
    station_id: str | None = None
    station_match_method: str | None = None
    station_distance_km: float | None = Field(default=None, allow_inf_nan=False)
    depth_provenance: Provenance | None = None
    required_loaded_draft_cm: int
    lighterage_draft_cm: int
    depth_deficit_cm: int
    navigable_window_days: int
    disruption_probability: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    timeline: list[ForecastTimelinePoint]
    sensor_health: SensorHealthInfo | None = None
    days: list[ForecastDayPoint] = Field(default_factory=list)
    route: list[RouteSegmentForecast] = Field(default_factory=list)
    provenance: Provenance


class ForecastMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_type: str
    horizon_days: int
    alert_threshold: float = Field(default=ALERT_THRESHOLD, allow_inf_nan=False)
    mae_depth_cm: float | None = Field(default=None, allow_inf_nan=False)
    rmse_depth_cm: float | None = Field(default=None, allow_inf_nan=False)
    mae_log_q: float | None = Field(default=None, allow_inf_nan=False)
    rmse_log_q: float | None = Field(default=None, allow_inf_nan=False)
    mae_discharge_m3s: float | None = Field(default=None, allow_inf_nan=False)
    nse_depth: float | None = Field(default=None, allow_inf_nan=False)
    pinball_p10: float | None = Field(default=None, allow_inf_nan=False)
    pinball_p50: float | None = Field(default=None, allow_inf_nan=False)
    pinball_p90: float | None = Field(default=None, allow_inf_nan=False)
    roc_auc_disruption: float | None = Field(default=None, allow_inf_nan=False)
    pr_auc_disruption: float | None = Field(default=None, allow_inf_nan=False)
    brier_score: float | None = Field(default=None, allow_inf_nan=False)
    ece_disruption: float | None = Field(default=None, allow_inf_nan=False)
    coverage_p10_p90: float | None = Field(default=None, allow_inf_nan=False)
    coverage_p05_lower: float | None = Field(default=None, allow_inf_nan=False)
    coverage_p02_lower: float | None = Field(default=None, allow_inf_nan=False)
    conformal_calibration: dict[str, Any] | None = None
    target_provenance_note_ru: str | None = None
    per_region_test_2026: dict[str, Any] | None = None
    data_sources: list[str]
    planned_integrations: list[str] = Field(default_factory=list)
    test_2026_bulletin: dict[str, Any] | None = None
    test_2026_glofas: dict[str, Any] | None = None
    cv_2012_2025: dict[str, Any] | None = None
    skill_by_h: list[dict[str, Any]] = Field(default_factory=list)
    coverage_by_quantile: dict[str, Any] | None = None
    dangerous_miss_rate: float | None = None
    false_alarm_rate: float | None = None
    depth_calibration_enabled: bool | None = None
    depth_calibration_status: str | None = None
    depth_calibration_note_ru: str | None = None
    val_2025: dict[str, Any] | None = None
    test_2026: dict[str, Any] | None = None
    overall_val_2025: dict[str, Any] | None = None
    overall_test_2026: dict[str, Any] | None = None
    walk_forward_cv_2021_2025: dict[str, Any] | None = None
    provenance: Provenance


class ForecastResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    region_id: str
    region_name: str
    as_of_date: str | None = None
    issued_at: str | None = None
    model_version: str | None = None
    horizon_days: int = 14
    freeze_up_date: str
    freeze_up_forecast: ForecastFreezeUp | None = None
    freeze_up_by_river: dict[str, ForecastFreezeUp] | None = None
    winter_road_open_date: str
    dead_gap_days: int
    scenario: ForecastScenario | None = None
    predicted_breakup_date: str | None = None
    predicted_freeze_up_date: str | None = None
    predicted_winter_road_open_date: str | None = None
    predicted_dead_gap_days: int | None = None
    ice_road_readiness: dict[str, Any] | None = None
    storm_downtime_risk: dict[str, Any] | None = None
    ice_calendar_method: str | None = None
    freeze_up_error_days: int | None = None
    winter_road_error_days: int | None = None
    ice_calendar_note_ru: str | None = None
    ice_forecast_provenance: Provenance | None = None
    fact_freeze_up_date: str | None = None
    fact_winter_road_open_date: str | None = None
    fact_dates_provenance: Provenance | None = None
    storm_date: str | None = None
    disruption_type: str | None = None
    disruption_date: str | None = None
    disruption_label_ru: str | None = None
    sentinel_available: bool = False
    alert_threshold: float = Field(default=ALERT_THRESHOLD, allow_inf_nan=False)
    first_alert_date: str | None = None
    cusum_early_drop_date: str | None = None
    cusum_lead_days_to_historical_disruption: int | None = None
    cusum_anchor_method: str | None = None
    cusum_historical_seasons_2015_2025: int | None = None
    cusum_historical_triggered_2015_2025: int | None = None
    cusum_historical_trigger_rate_2015_2025: float | None = Field(default=None, allow_inf_nan=False)
    cusum_non_drought_far_2015_2025: float | None = Field(default=None, allow_inf_nan=False)
    cusum_note_ru: str | None = None
    crisis_peak_date: str | None = None
    hydro_onset_date: str | None = None
    hydro_trough_date: str | None = None
    historical_disruption_date: str | None = None
    computed_lead_warning_days: int | None = None
    lead_days_to_hydro_onset: int | None = None
    lead_days_to_historical_disruption: int | None = None
    summer_false_alarm_rate: float | None = Field(default=None, allow_inf_nan=False)
    lead_warning_note_ru: str | None = None
    overall_disruption_probability: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    overall_risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    nodes: list[ForecastNode]
    metrics: ForecastMetrics
    model_bundle_sha256: str | None = None
    applicability_boundaries_ru: list[str] = Field(default_factory=list)
    provenance: Provenance = "MODEL"


class ScrubberDayPoint(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: str
    h: int = Field(ge=1)
    depth_p50_cm: float = Field(ge=0.0)
    depth_p10_cm: float = Field(ge=0.0)
    depth_p05_cm: float = Field(ge=0.0)
    depth_p02_cm: float = Field(ge=0.0)
    depth_p01_cm: float = Field(ge=0.0)
    p_below_std_draft: float = Field(ge=0.0, le=1.0)
    p_below_lgt_draft: float = Field(ge=0.0, le=1.0)


class ScrubberNodeSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")

    disruption_probability: float = Field(ge=0.0, le=1.0)
    navigable_window_days: int = Field(ge=0)
    forecast_min_depth_cm: int = Field(ge=0)
    depth_provenance: Provenance | None = None
    days: list[ScrubberDayPoint]


class ScrubberDateSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")

    as_of_date: str
    overall_disruption_probability: float = Field(ge=0.0, le=1.0)
    overall_risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    freeze_up_forecast: ForecastFreezeUp | None = None
    nodes: dict[str, ScrubberNodeSnapshot]


class ForecastScrubberResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    region_id: str
    date_from: str
    date_to: str
    model_version: str | None = None
    dates: list[ScrubberDateSnapshot]
    provenance: Provenance = "MODEL"


class AsWas2026(BaseModel):
    model_config = ConfigDict(extra="allow")

    summary_ru: str
    planned_tons: float = Field(allow_inf_nan=False)
    river_delivered_tons: float = Field(allow_inf_nan=False)
    river_completion_pct: float = Field(allow_inf_nan=False)
    shortfall_tons: float = Field(allow_inf_nan=False)
    emergency_aviation_tons: float = Field(allow_inf_nan=False)
    emergency_aviation_flights: int
    emergency_aviation_cost_mln_rub: float | None = Field(default=None, allow_inf_nan=False)
    estimated_total_cost_mln_rub: float = Field(allow_inf_nan=False)
    extra_emergency_cost_mln_rub: float = Field(allow_inf_nan=False)
    climate_dead_gap_days: int | None = None
    logistics_cutoff_gap_days: int | None = None
    field_provenance: dict[str, Provenance] = Field(default_factory=dict)
    provenance: Provenance
    provenance_notes: str


class CompareDeltas(BaseModel):
    model_config = ConfigDict(extra="allow")

    baseline_cost_saving_mln_rub: float = Field(allow_inf_nan=False)
    baseline_aviation_cost_saving_mln_rub: float | None = Field(default=None, allow_inf_nan=False)
    baseline_avia_flights_avoided: int
    cat1_completion_baseline_pct: float = Field(allow_inf_nan=False)
    cat1_timely_baseline_pct: float = Field(allow_inf_nan=False)
    demurrage_saving_baseline_mln_rub: float = Field(allow_inf_nan=False)
    cost_comparison_basis_ru: str | None = None
    status_quo_total_cost_mln_rub: float | None = Field(default=None, allow_inf_nan=False)
    carrier_k1_saving_baseline_mln_rub: float | None = Field(default=None, allow_inf_nan=False)
    budget_k2_saving_baseline_mln_rub: float | None = Field(default=None, allow_inf_nan=False)
    baseline_avia_flights_avoided_vs_status_quo: int | None = None
    provenance: Provenance


class SeasonRunSummary(BaseModel):
    """One daily season simulation (status quo or scenario) on actual 2026 depths."""

    model_config = ConfigDict(extra="allow")

    switch_date: str | None = None
    total_cost_mln_rub: float = Field(allow_inf_nan=False)
    freight_cost_mln_rub: float = Field(allow_inf_nan=False)
    demurrage_cost_mln_rub: float = Field(allow_inf_nan=False)
    unmet_penalty_mln_rub: float = Field(allow_inf_nan=False)
    river_tons: float = Field(allow_inf_nan=False)
    lighterage_tons: float = Field(allow_inf_nan=False)
    winter_road_tons: float = Field(allow_inf_nan=False)
    aviation_tons: float = Field(allow_inf_nan=False)
    aviation_flights: int
    unmet_tons: float = Field(allow_inf_nan=False)
    failed_trips_loaded: int
    failed_trips_empty_return: int
    idle_vessel_days: float = Field(allow_inf_nan=False)
    actual_depth_source_counts: dict[str, int] = Field(default_factory=dict)
    cat1_timely_pre_freeze_pct: float = Field(allow_inf_nan=False)
    risk_quantile: float | None = Field(default=None, ge=0.05, le=0.50, allow_inf_nan=False)


class StatusQuo2026(SeasonRunSummary):
    label_ru: str
    calibration_vs_fact_ru: str
    provenance: Provenance


class Compare2026Response(BaseModel):
    model_config = ConfigDict(extra="allow")

    region_id: str
    region_name: str
    primary_horizon_days: int = Field(default=14, ge=1, le=14)
    rolling_risk_quantile: float | None = Field(default=None, ge=0.05, le=0.50, allow_inf_nan=False)
    scenario_labels_ru: dict[str, str] = Field(default_factory=dict)
    as_was_2026: AsWas2026
    baseline_scenario: ReroutePlan
    deltas: CompareDeltas
    status_quo_2026: StatusQuo2026 | None = None
    scenario_runs: dict[str, SeasonRunSummary] = Field(default_factory=dict)
    rolling_days: int | None = None
    failed_trips: int | None = None
    actual_depth_source: str | None = None


class SecurityBoundaries(BaseModel):
    pdn_152fz_processed: bool
    fgis_write_back: bool
    fstec_17_required_for_pilot: bool
    closed_government_data_required: bool
    offline_capable: bool


class UpdateSchedule(BaseModel):
    hydrometeo_ingest: str
    satellite_dzz_ingest: str
    reroute_trigger: str


class InputContractSpec(BaseModel):
    required_fields: list[str]
    closed_government_data_required: bool


class ShadowModeStage(BaseModel):
    stage: str
    period: str
    mode: str
    fgis_write: bool
    pdn_152fz: bool
    deliverable: str
    kpi: str


class ExportOutputPayload(BaseModel):
    region_id: str
    overall_risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    overall_disruption_probability: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    solver_backend: Literal["scipy_highs_milp", "deterministic_fallback"] = "scipy_highs_milp"
    cat1_timely_pre_freeze_pct: float = Field(default=0.0, ge=0.0, le=100.0, allow_inf_nan=False)
    fleet_metrics: CorporateFleetMetrics
    recommended_summary: RerouteSummary
    solver_diagnostics: SolverDiagnostics | None = None
    shadow_prices: list[ShadowPriceItem] = Field(default_factory=list)
    rejected_measures: list[RejectedMeasure] = Field(default_factory=list)
    robustness: RobustnessSummary | None = None
    counterfactuals: list[CounterfactualImpact]
    data_sources: list[str] = Field(default_factory=list)
    recommended_actions_count: int = Field(ge=0)
    recommended_actions: list[RerouteAction]


class SensitivityGridCell(BaseModel):
    water_drop_cm: int = Field(ge=0)
    early_warning_days: int = Field(ge=1)
    total_cost_mln_rub: float = Field(ge=0.0, allow_inf_nan=False)
    aviation_flights: int = Field(ge=0)
    lighterage_tons: float = Field(ge=0.0, allow_inf_nan=False)
    cat1_timely_pre_freeze_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    groundings: int = Field(ge=0)
    solve_ms: float = Field(ge=0.0, allow_inf_nan=False)


class ForecastBiasSensitivityRow(BaseModel):
    bias_cm: int
    total_cost_mln_rub: float = Field(ge=0.0, allow_inf_nan=False)
    delta_cost_mln_rub: float = Field(allow_inf_nan=False)
    aviation_flights: int = Field(ge=0)
    groundings: int = Field(ge=0)


class RegionSensitivityResponse(BaseModel):
    region_id: str
    generated_at: str
    water_drop_values: list[int]
    lead_days_values: list[int]
    grid: list[SensitivityGridCell]
    forecast_bias_sensitivity: list[ForecastBiasSensitivityRow] = Field(default_factory=list)
    latency_p50_ms: float = Field(ge=0.0, allow_inf_nan=False)
    latency_p95_ms: float = Field(ge=0.0, allow_inf_nan=False)
    computed_lead_warning_days: int | None = None
    first_alert_date: str | None = None
    crisis_peak_date: str | None = None
    summer_false_alarm_rate: float | None = Field(default=None, allow_inf_nan=False)
    provenance: Provenance = "MODEL"


class SimulateRegionRequest(BaseModel):
    region: dict[str, Any] = Field(
        description="Полная конфигурация произвольного арктического региона (формат элемента data/regions_2026.json)"
    )
    request: RerouteRequest = Field(default_factory=RerouteRequest)
    with_counterfactuals: bool = Field(default=True)


class SimulateRegionResponse(BaseModel):
    region_id: str
    region_name: str
    forecast: ForecastResponse
    plan: ReroutePlan
    provenance: Provenance = "MODEL"


class DropInRegionResponse(BaseModel):
    region_id: str
    region_name: str
    short_name: str
    is_dynamic: bool = True
    registered: bool = True
    solve_time_ms: float = Field(ge=0.0)
    total_time_ms: float = Field(ge=0.0)
    region_summary: RegionListItem
    forecast: ForecastResponse
    plan: ReroutePlan
    message_ru: str
    provenance: Provenance = "MODEL"


class ExportContractResponse(BaseModel):
    contract_version: str
    generated_at_utc: str
    deployment_mode: Literal["STANDALONE_SHADOW_MODE"]
    fgis_modification_required: bool
    standards: list[str]
    csv_export_columns: list[str]
    security_boundaries: SecurityBoundaries
    update_schedule: UpdateSchedule
    input_contract: InputContractSpec
    shadow_mode_roadmap: list[ShadowModeStage]
    output_payload: ExportOutputPayload


class ContractCheckItem(BaseModel):
    rule: str
    passed: bool
    detail: str


class ContractValidationResponse(BaseModel):
    valid: bool
    passed_count: int = Field(ge=0)
    total_checks: int = Field(ge=0)
    checks: list[ContractCheckItem]
    errors: list[str]


class SentinelSceneMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    stac_id: str
    date: str
    cloud_cover_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    water_pixel_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    water_width_proxy_m: float = Field(ge=0.0, allow_inf_nan=False)
    phase: str


class SentinelDelta(BaseModel):
    model_config = ConfigDict(extra="allow")

    water_area_change_pct: float = Field(allow_inf_nan=False)
    width_change_pct: float = Field(allow_inf_nan=False)
    days_between: int
    summary_ru: str


class SentinelEvenkiaResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    region_id: str
    location: str
    source: str
    bbox: list[float] = Field(min_length=4, max_length=4)
    asset_image: str
    repo_image_path: str
    high_water: SentinelSceneMetrics
    low_water: SentinelSceneMetrics
    delta: SentinelDelta
    methodology: str
    provenance: str
    generated_at_utc: str


class ProvenanceResponse(BaseModel):
    contract_version: str
    deployment_mode: Literal["STANDALONE_SHADOW_MODE"] = "STANDALONE_SHADOW_MODE"
    fgis_write_back: bool = False
    pdn_152fz_processed: bool = False
    offline_capable: bool = True
    model_bundle_path: str
    model_bundle_sha256: str | None = None
    metrics_artifact_sha256: str | None = None
    regions_dataset_sha256: str | None = None
    precomputed_sha256: str | None = None
    applicability_boundaries_title_ru: str = APPLICABILITY_BOUNDARIES_TITLE_RU
    applicability_boundaries_ru: list[str]
    provenance_legend_ru: dict[str, str]
    provenance: Provenance = "MODEL"


class ShoalsSarGeometry(BaseModel):
    type: str
    coordinates: (
        list[float]
        | list[list[float]]
        | list[list[list[float]]]
        | list[list[list[list[float]]]]
    )


class ShoalsSarFeature(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["Feature"]
    properties: dict[str, Any]
    geometry: ShoalsSarGeometry


class ShoalsSarFeatureCollection(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["FeatureCollection"]
    name: str | None = None
    region_id: str
    available: bool
    features_count: int = Field(default=0, ge=0)
    sensor: str | None = None
    method: str | None = None
    note_ru: str | None = None
    provenance: str = "MODEL"
    features: list[ShoalsSarFeature] = Field(default_factory=list)


class _Sprint4RequestFields(BaseModel):
    """Необязательные поля Sprint 4B (общие для котировки и портфеля). По умолчанию — legacy-поведение."""

    as_of_date: str | None = Field(default=None, description="Дата выпуска прогноза/решения YYYY-MM-DD")
    objective: Objective | None = Field(default=None)
    max_budget_increase_pct: float | None = Field(default=None, ge=0.0, le=500.0, allow_inf_nan=False)
    allow_aviation: bool = Field(default=True)
    allow_partial_load: bool = Field(default=True)
    allow_reallocation: bool = Field(default=True)

    def base_request(self) -> RerouteRequest:
        return RerouteRequest(
            as_of_date=self.as_of_date,
            water_drop_cm=self.water_drop_cm,  # type: ignore[attr-defined]
            early_warning_days=self.early_warning_days,  # type: ignore[attr-defined]
            storm_disruption=self.storm_disruption,  # type: ignore[attr-defined]
            allow_lighterage=self.allow_lighterage,  # type: ignore[attr-defined]
            allow_winter_road=self.allow_winter_road,  # type: ignore[attr-defined]
            scenario=self.scenario,  # type: ignore[attr-defined]
            objective=self.objective,
            max_budget_increase_pct=self.max_budget_increase_pct,
            allow_aviation=self.allow_aviation,
            allow_partial_load=self.allow_partial_load,
            allow_reallocation=self.allow_reallocation,
        )


class HitlQuoteRequest(_Sprint4RequestFields):
    water_drop_cm: int = Field(default=0, ge=0, le=120)
    early_warning_days: int = Field(default=14, ge=3, le=14)
    storm_disruption: bool = Field(default=True)
    allow_lighterage: bool = Field(default=True)
    allow_winter_road: bool = Field(default=True)
    scenario: Literal["baseline"] = Field(default="baseline")
    excluded_actions: list[str] = Field(default_factory=list)
    node_caps: dict[str, dict[str, float]] = Field(default_factory=dict)
    plan_id: str | None = Field(default=None, max_length=64, description="Котировать правки к сохранённому плану")
    recommendation_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _validate_caps(self) -> "HitlQuoteRequest":
        # Reuse RerouteRequest validation & normalization for excluded_actions, node_caps & Sprint 4B fields
        validated = RerouteRequest(
            as_of_date=self.as_of_date,
            water_drop_cm=self.water_drop_cm,
            early_warning_days=self.early_warning_days,
            storm_disruption=self.storm_disruption,
            allow_lighterage=self.allow_lighterage,
            allow_winter_road=self.allow_winter_road,
            scenario=self.scenario,
            objective=self.objective,
            max_budget_increase_pct=self.max_budget_increase_pct,
            allow_aviation=self.allow_aviation,
            allow_partial_load=self.allow_partial_load,
            allow_reallocation=self.allow_reallocation,
            excluded_actions=self.excluded_actions,
            node_caps=self.node_caps,
        )
        self.as_of_date = validated.as_of_date
        self.excluded_actions = validated.excluded_actions
        self.node_caps = validated.node_caps
        return self


class HitlQuoteResponse(BaseModel):
    quote_id: str
    region_id: str
    scenario: Literal["baseline"]
    created_at_utc: str
    excluded_actions: list[str] = Field(default_factory=list)
    node_caps: dict[str, dict[str, float]] = Field(default_factory=dict)
    baseline_sha256: str
    plan_sha256: str
    compute_ms: float = Field(ge=0.0, allow_inf_nan=False)
    delta_cost_mln_rub: float = Field(allow_inf_nan=False)
    delta_cost_pct: float = Field(allow_inf_nan=False)
    delta_aviation_flights: int
    delta_cat1_timely_pre_freeze_pct: float = Field(allow_inf_nan=False)
    delta_unmet_tons: float = Field(allow_inf_nan=False)
    risk_tier: HitlRiskTier
    critical_budget_impact: bool
    requires_reason_confirmation: bool
    slo_411fz_status: Slo411fzStatus
    risk_reasons_ru: list[str] = Field(default_factory=list)
    price_of_override_ru: str
    baseline_summary: RerouteSummary
    quoted_summary: RerouteSummary
    quoted_plan: ReroutePlan
    fgis_write_back: bool = False
    provenance: Provenance = "MODEL"
    as_of_date: str | None = None
    forecast_issue_date: str | None = None
    plan_id: str | None = None
    recommendation_id: str | None = None


class HitlCommitRequest(BaseModel):
    quote_id: str = Field(min_length=1, max_length=64)
    expected_plan_sha256: str = Field(min_length=64, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=128)
    approved_by: str = Field(default="Диспетчер штаба", max_length=120)
    reason_code: str | None = Field(default=None, max_length=80)
    reason_text: str | None = Field(default=None, max_length=500)
    confirm_red_override: bool = Field(default=False)


class HitlJournalEntry(BaseModel):
    commit_id: str
    quote_id: str
    region_id: str
    scenario: Literal["baseline"]
    idempotency_key: str
    committed_at_utc: str
    approved_by: str
    reason_code: str | None = None
    reason_text: str | None = None
    excluded_actions: list[str] = Field(default_factory=list)
    node_caps: dict[str, dict[str, float]] = Field(default_factory=dict)
    plan_sha256: str
    baseline_sha256: str
    risk_tier: HitlRiskTier
    critical_budget_impact: bool
    slo_411fz_status: Slo411fzStatus
    delta_cost_mln_rub: float = Field(allow_inf_nan=False)
    delta_cost_pct: float = Field(allow_inf_nan=False)
    delta_aviation_flights: int
    delta_cat1_timely_pre_freeze_pct: float = Field(allow_inf_nan=False)
    delta_unmet_tons: float = Field(allow_inf_nan=False)
    price_of_override_ru: str
    quoted_summary: RerouteSummary
    fgis_write_back: bool = False
    provenance: Provenance = "MODEL"


class HitlCommitResponse(BaseModel):
    committed: bool = True
    idempotent_replay: bool = False
    commit_id: str
    quote_id: str
    region_id: str
    plan_sha256: str
    risk_tier: HitlRiskTier
    slo_411fz_status: Slo411fzStatus
    entry: HitlJournalEntry
    committed_plan: ReroutePlan
    fgis_write_back: bool = False
    provenance: Provenance = "MODEL"
    plan_id: str | None = None
    recommendation_id: str | None = None
    decision_id: str | None = None
    alert_ids: list[str] = Field(default_factory=list)


class HitlJournalResponse(BaseModel):
    region_id: str
    entries_count: int = Field(ge=0)
    entries: list[HitlJournalEntry] = Field(default_factory=list)
    fgis_write_back: bool = False
    provenance: Provenance = "MODEL"


class ParetoPortfolioRequest(_Sprint4RequestFields):
    water_drop_cm: int = Field(default=0, ge=0, le=120)
    early_warning_days: int = Field(default=14, ge=3, le=14)
    storm_disruption: bool = Field(default=True)
    allow_lighterage: bool = Field(default=True)
    allow_winter_road: bool = Field(default=True)
    scenario: Literal["baseline"] = Field(default="baseline")
    excluded_actions: list[str] = Field(default_factory=list)
    node_caps: dict[str, dict[str, float]] = Field(default_factory=dict)

    portfolio_mode: Literal["legacy_scenarios", "objectives"] = Field(default="legacy_scenarios")
    baseline_plan_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _validate_caps(self) -> "ParetoPortfolioRequest":
        validated = RerouteRequest(
            as_of_date=self.as_of_date,
            water_drop_cm=self.water_drop_cm,
            early_warning_days=self.early_warning_days,
            storm_disruption=self.storm_disruption,
            allow_lighterage=self.allow_lighterage,
            allow_winter_road=self.allow_winter_road,
            scenario=self.scenario,
            objective=self.objective,
            max_budget_increase_pct=self.max_budget_increase_pct,
            allow_aviation=self.allow_aviation,
            allow_partial_load=self.allow_partial_load,
            allow_reallocation=self.allow_reallocation,
            excluded_actions=self.excluded_actions,
            node_caps=self.node_caps,
        )
        self.as_of_date = validated.as_of_date
        self.excluded_actions = validated.excluded_actions
        self.node_caps = validated.node_caps
        return self


class ParetoPortfolioResponse(BaseModel):
    region_id: str
    scenario: Literal["baseline"]
    strategies: list[ParetoStrategy]
    compute_ms: float = Field(ge=0.0, allow_inf_nan=False)
    fgis_write_back: bool = False
    provenance: Provenance = "MODEL"
    portfolio_mode: Literal["legacy_scenarios", "objectives"] = "legacy_scenarios"
    forecast_issue_date: str | None = None


class McpJsonRpcRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    jsonrpc: str = Field(default="2.0")
    id: str | int | None = None
    method: str = Field(min_length=1, max_length=120)
    params: dict[str, Any] | None = None


class McpJsonRpcResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    jsonrpc: str = Field(default="2.0")
    id: str | int | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class McpToolSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    description: str
    inputSchema: dict[str, Any]
    annotations: dict[str, Any] | None = None


class McpDiscoveryResponse(BaseModel):
    protocol: str = "mcp-stateless-jsonrpc-2.0"
    endpoint: str = "/api/mcp"
    stateless: bool = True
    fgis_write_back: bool = False
    server_info: dict[str, Any]
    tools_count: int = Field(ge=0)
    tools: list[McpToolSpec] = Field(default_factory=list)


class SarShoalsFeatureCollection(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["FeatureCollection"]
    name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    features: list[GeoFeature]


# ---------------------------------------------------------------------------
# FastAPI App, CORS & Exception Handling
# ---------------------------------------------------------------------------


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
    # Sprint 4B: PostgreSQL штаба (миграции, восстановление job, алерты скраббера). Без БД API стартует,
    # а эндпоинты штаба/LATCH отвечают 503 storage_unavailable.
    ops_bootstrap.try_startup()
    yield


app = FastAPI(title="Северный завоз AI — Команда #3 «АйТам»", version=CONTRACT_VERSION, lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


def _sanitize_non_finite(obj: Any, _depth: int = 0) -> Any:
    """Replace NaN/Infinity floats and BaseException values so 422 JSON encoding never fails."""
    if _depth > 32:
        return repr(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, BaseException):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_non_finite(v, _depth + 1) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_non_finite(v, _depth + 1) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def _request_validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    safe_errors = _sanitize_non_finite(exc.errors())
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(safe_errors)},
    )


@app.exception_handler(OpsError)
async def _ops_error_handler(_request: Request, exc: OpsError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail, "error_code": exc.error_code})


@app.exception_handler(StorageUnavailable)
async def _storage_unavailable_handler(_request: Request, _exc: StorageUnavailable) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": "Хранилище штаба (PostgreSQL) недоступно: задайте OPS_DATABASE_URL и запустите БД",
            "error_code": "storage_unavailable",
        },
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": "Внутренняя ошибка сервера при обработке запроса"},
    )


def canonicalize_openapi_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Normalize Pydantic/FastAPI minor-version OpenAPI noise without dropping constraints.

    Pydantic >= 2.12 emits explicit ``"additionalProperties": true`` (the JSON Schema
    default) on untyped ``type: "object"`` nodes (``dict[str, Any]``) and adds optional
    ``ctx`` / ``input`` properties to the built-in ``ValidationError`` schema. Stripping
    only those version-dependent defaults keeps ``docs/api/openapi.json`` parity checks
    stable across Pydantic 2.10 (requirements pin) and Pydantic 2.12 (Python 3.13 host).
    """

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            is_untyped_obj = node.get("type") == "object" and "properties" not in node
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k == "additionalProperties" and v is True and is_untyped_obj:
                    continue
                out[k] = _walk(v)
            return out
        if isinstance(node, list):
            return [_walk(x) for x in node]
        return node

    normalized: dict[str, Any] = _walk(spec)
    val_err = normalized.get("components", {}).get("schemas", {}).get("ValidationError")
    if isinstance(val_err, dict) and isinstance(val_err.get("properties"), dict):
        val_err["properties"].pop("ctx", None)
        val_err["properties"].pop("input", None)
    return normalized


# ---------------------------------------------------------------------------
# Sprint 4B: Оперативный штаб и Геоинформационный центр (/api/ops, PostgreSQL)
# ---------------------------------------------------------------------------

def _ops_list_regions() -> list[dict[str, Any]]:
    return list(_load_all_regions().values())


def _ops_on_model_published() -> None:
    with _COMPUTE_CACHE_LOCK:
        _COMPUTE_CACHE.clear()
    try:
        from ml.forecast_model import clear_forecast_caches

        clear_forecast_caches()
    except Exception:  # noqa: BLE001
        pass
    try:
        from solver.rolling import clear_rolling_cache

        clear_rolling_cache()
    except Exception:  # noqa: BLE001
        pass
    try:
        invalidate_stress_caches()
    except Exception:  # noqa: BLE001
        pass


def _include_ops_router() -> None:
    from fastapi import Depends

    from backend.ops.router import build_router

    ops_bootstrap.configure(lambda rid: _get(rid), _ops_list_regions, lambda: _load_scrubber_payload())
    ops_bootstrap.set_model_published_hook(_ops_on_model_published)
    app.include_router(
        build_router(lambda rid: _get(rid), _ops_list_regions, lambda: _load_scrubber_payload()),
        dependencies=[Depends(ops_bootstrap.ensure_ready)],
    )


# ---------------------------------------------------------------------------
# Region Data Loading (atomic mtime-cached, copy-safe) & Helpers
# ---------------------------------------------------------------------------

_REGIONS_CACHE_LOCK = threading.Lock()
_REGIONS_CACHE_STATE: tuple[tuple[str, int, int], dict[str, dict[str, Any]]] | None = None

_SENSITIVITY_CACHE_LOCK = threading.Lock()
_SENSITIVITY_CACHE_STATE: tuple[tuple[str, int, int], dict[str, Any]] | None = None

_PRECOMPUTED_CACHE_LOCK = threading.Lock()
_PRECOMPUTED_CACHE_STATE: tuple[tuple[str, int, int], dict[str, Any]] | None = None

_GEO_CACHE_LOCK = threading.Lock()
_GEO_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_GEO_CACHE_MAXSIZE = 32

_COMPUTE_CACHE_LOCK = threading.Lock()
_COMPUTE_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_COMPUTE_CACHE_MAXSIZE = 256

_SHA256_CACHE_LOCK = threading.Lock()
_SHA256_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_SHA256_CACHE_MAXSIZE = 32

# LATCH HITL (котировки, ключи идемпотентности, журнал) хранится в PostgreSQL: backend/ops/hitl.py.
_HITL_JOURNAL_MAX_PER_REGION = 200


def clear_hitl_state() -> None:
    """Очистка состояния LATCH/штаба для тестов: таблицы тестовой PostgreSQL (если настроена)."""
    if _ops_database_url() is not None:
        truncate_all_for_tests()
        ops_bootstrap.invalidate_data()


def _cached_file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _SHA256_CACHE_LOCK:
        cached = _SHA256_CACHE.get(key)
        if cached is not None:
            _SHA256_CACHE.move_to_end(key)
            return cached
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
    with _SHA256_CACHE_LOCK:
        _SHA256_CACHE[key] = digest
        _SHA256_CACHE.move_to_end(key)
        while len(_SHA256_CACHE) > _SHA256_CACHE_MAXSIZE:
            _SHA256_CACHE.popitem(last=False)
    return digest


def _file_sig(path: Path) -> tuple[str, int, int]:
    try:
        st = path.stat()
        return (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(path), -1, -1)


def _artifact_version_key() -> tuple[Any, ...]:
    return (
        _file_sig(DATA_PATH),
        _file_sig(ML_BUNDLE_PATH),
        _file_sig(ML_METRICS_PATH),
    )


def _region_input_key(region: dict[str, Any]) -> tuple[Any, ...]:
    """Отпечаток содержимого региона и входных рядов (R4 #5, R2 #8).

    Повторный drop-in с тем же id, но другим спросом/флотом, или обновление бюллетеня/рядов точек
    на работающем сервере не должны возвращать старый результат из LRU.
    """
    from ml.config import BULLETIN_DIR, POINTS_DIR

    canonical = json.dumps(region, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    point_ids = sorted(
        {str(seg["point_id"]) for node in region.get("nodes", []) for seg in node.get("route", []) if seg.get("point_id")}
    )
    return (
        hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24],
        _file_sig(BULLETIN_DIR / "depths_2026.csv"),
        tuple(_file_sig(POINTS_DIR / f"{pid}.csv") for pid in point_ids),
    )


def _clone_cached_value(val: Any) -> Any:
    if isinstance(val, BaseModel):
        return val.model_copy(deep=True)
    return copy.deepcopy(val)


def _compute_cache_get(key: tuple[Any, ...]) -> tuple[bool, Any]:
    with _COMPUTE_CACHE_LOCK:
        if key in _COMPUTE_CACHE:
            _COMPUTE_CACHE.move_to_end(key)
            cached = _COMPUTE_CACHE[key]
        else:
            return False, None
    return True, _clone_cached_value(cached)


def _compute_cache_set(key: tuple[Any, ...], value: Any) -> None:
    stored = _clone_cached_value(value)
    with _COMPUTE_CACHE_LOCK:
        _COMPUTE_CACHE[key] = stored
        _COMPUTE_CACHE.move_to_end(key)
        while len(_COMPUTE_CACHE) > _COMPUTE_CACHE_MAXSIZE:
            _COMPUTE_CACHE.popitem(last=False)


def _load_regions_ref() -> dict[str, dict[str, Any]]:
    global _REGIONS_CACHE_STATE
    try:
        st = DATA_PATH.stat()
    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail="Реестр регионов data/regions_2026.json недоступен",
        ) from exc

    key = (str(DATA_PATH), st.st_mtime_ns, st.st_size)
    state = _REGIONS_CACHE_STATE
    if state is not None and state[0] == key:
        return state[1]

    with _REGIONS_CACHE_LOCK:
        state = _REGIONS_CACHE_STATE
        if state is not None and state[0] == key:
            return state[1]
        try:
            raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
            regions_list = raw["regions"]
            if not isinstance(regions_list, list):
                raise TypeError("regions must be a list")
            result: dict[str, dict[str, Any]] = {}
            for r in regions_list:
                rid = r["region_id"]
                if not isinstance(rid, str) or not rid.strip():
                    raise ValueError("Invalid region_id")
                if rid in result:
                    raise ValueError(f"Duplicate region_id: {rid}")
                result[rid] = r
        except HTTPException:
            raise
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail="Ошибка структуры реестра регионов data/regions_2026.json",
            ) from exc

        _REGIONS_CACHE_STATE = (key, result)
        return result


def _load_regions() -> dict[str, dict[str, Any]]:
    return copy.deepcopy(_load_regions_ref())


def _load_all_regions() -> dict[str, dict[str, Any]]:
    combined = dict(_load_regions())
    dynamic = get_dynamic_regions()
    if dynamic:
        combined.update(dynamic)
    return combined


def _get(rid: str) -> dict[str, Any]:
    regs = _load_regions_ref()
    if rid in regs:
        return copy.deepcopy(regs[rid])
    dynamic = get_dynamic_regions()
    if rid in dynamic:
        return copy.deepcopy(dynamic[rid])
    safe_rid = rid[:64]
    raise HTTPException(status_code=404, detail=f"Регион '{safe_rid}' не найден")


def _region_list_item(r: dict[str, Any], season: SeasonFilter = "all") -> dict[str, Any]:
    row = {
        k: r[k]
        for k in (
            "region_id",
            "name",
            "short_name",
            "year",
            "rivers",
            "center",
            "planned_tons",
            "delivered_fact_tons",
            "fact_completion_pct",
            "provenance",
        )
    }
    carrier = r.get("carrier") or {}
    row["sentinel_available"] = bool(r.get("sentinel_available", False))
    row["total_arctic_fleet_vessels"] = carrier.get("total_arctic_fleet_vessels")
    row["affected_vessels_count"] = carrier.get("affected_vessels_count")
    row["season_filter"] = season
    row["season_meta"] = _season_meta(r, season)
    row["is_dynamic"] = bool(r.get("is_dynamic", False))
    row["fleet"] = [
        {
            "type": str(f.get("type", "")),
            "name": str(f.get("name", f.get("type", ""))),
            "capacity_tons": f["capacity_tons"],
            "max_seasonal_capacity_tons": f.get("max_seasonal_capacity_tons"),
            "draft_loaded_cm": f.get("draft_loaded_cm"),
            "provenance": f.get("provenance", "ASSUMPTION"),
        }
        for f in r.get("fleet", [])
        if isinstance(f, dict) and isinstance(f.get("capacity_tons"), (int, float))
    ]
    row["nodes"] = [
        {
            "node_id": str(n.get("id", "")),
            "name": str(n.get("name", n.get("id", ""))),
            "river": str(n.get("river", "")),
            "population": n.get("population"),
            "demand_cat1_tons": n.get("demand_cat1_tons"),
            "demand_cat2_tons": n.get("demand_cat2_tons"),
            "delivered_fact_tons": n.get("delivered_fact_tons"),
            "provenance": n.get("provenance", "ASSUMPTION"),
        }
        for n in r.get("nodes", [])
        if isinstance(n, dict) and n.get("id")
    ]
    return row


def _resolve_geo_path(region_id: str, region: dict[str, Any]) -> Path:
    fname = region.get("geojson_file") or GEO_FILE_BY_REGION.get(region_id) or f"{region_id}.geojson"
    if not isinstance(fname, str) or not fname.strip():
        raise HTTPException(status_code=404, detail=f"GeoJSON для региона '{region_id[:64]}' не настроен")
    geo_root = GEO_DIR.resolve()
    candidate = (geo_root / fname).resolve()
    try:
        candidate.relative_to(geo_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=f"GeoJSON для региона '{region_id[:64]}' не найден") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"GeoJSON для региона '{region_id[:64]}' не найден")
    return candidate


def _load_geo_payload(geo_path: Path) -> dict[str, Any]:
    try:
        st = geo_path.stat()
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Повреждён файл GeoJSON") from exc

    key = (str(geo_path), st.st_mtime_ns, st.st_size)
    with _GEO_CACHE_LOCK:
        cached = _GEO_CACHE.get(key)
        if cached is not None:
            _GEO_CACHE.move_to_end(key)
            return copy.deepcopy(cached)

    try:
        parsed = json.loads(geo_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("GeoJSON root must be an object")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="Повреждён файл GeoJSON") from exc

    with _GEO_CACHE_LOCK:
        _GEO_CACHE[key] = copy.deepcopy(parsed)
        _GEO_CACHE.move_to_end(key)
        while len(_GEO_CACHE) > _GEO_CACHE_MAXSIZE:
            _GEO_CACHE.popitem(last=False)
    return parsed


def _csv_safe(val: Any) -> Any:
    if isinstance(val, str) and val:
        stripped = val.lstrip(" \t\r\n")
        if val[0] in ("=", "+", "-", "@", "\t", "\r", "\n") or (
            stripped and stripped[0] in ("=", "+", "-", "@")
        ):
            return "'" + val
    return val


def _is_finite_number(val: Any) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _find_non_finite_paths(obj: Any, path: str = "$", depth: int = 0, out: list[str] | None = None) -> list[str]:
    if out is None:
        out = []
    if len(out) >= _MAX_ERROR_DETAILS or depth > 20:
        return out
    if isinstance(obj, float) and not math.isfinite(obj):
        out.append(f"{path}={obj!r}")
    elif isinstance(obj, int) and not isinstance(obj, bool):
        try:
            if not math.isfinite(float(obj)):
                out.append(f"{path}=<overflow int>")
        except OverflowError:
            out.append(f"{path}=<overflow int>")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _find_non_finite_paths(v, f"{path}.{k}", depth + 1, out)
            if len(out) >= _MAX_ERROR_DETAILS:
                break
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _find_non_finite_paths(v, f"{path}[{idx}]", depth + 1, out)
            if len(out) >= _MAX_ERROR_DETAILS:
                break
    return out


_SCRUBBER_CACHE_LOCK = threading.Lock()
_SCRUBBER_CACHE_STATE: tuple[tuple[str, int, int], dict[str, Any]] | None = None


def _load_scrubber_payload() -> dict[str, Any] | None:
    global _SCRUBBER_CACHE_STATE
    if not SCRUBBER_PATH.is_file():
        return None
    try:
        st = SCRUBBER_PATH.stat()
        key = (str(SCRUBBER_PATH), st.st_mtime_ns, st.st_size)
        state = _SCRUBBER_CACHE_STATE
        if state is not None and state[0] == key:
            return state[1]
        with _SCRUBBER_CACHE_LOCK:
            state = _SCRUBBER_CACHE_STATE
            if state is not None and state[0] == key:
                return state[1]
            parsed = json.loads(SCRUBBER_PATH.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict) or not isinstance(parsed.get("regions"), dict):
                return None
            _SCRUBBER_CACHE_STATE = (key, parsed)
            return parsed
    except (OSError, json.JSONDecodeError):
        return None


def _load_sensitivity_payload() -> dict[str, Any] | None:
    global _SENSITIVITY_CACHE_STATE
    if not SENSITIVITY_PATH.is_file():
        return None
    try:
        st = SENSITIVITY_PATH.stat()
        key = (str(SENSITIVITY_PATH), st.st_mtime_ns, st.st_size)
        state = _SENSITIVITY_CACHE_STATE
        if state is not None and state[0] == key:
            return copy.deepcopy(state[1])
        with _SENSITIVITY_CACHE_LOCK:
            state = _SENSITIVITY_CACHE_STATE
            if state is not None and state[0] == key:
                return copy.deepcopy(state[1])
            parsed = json.loads(SENSITIVITY_PATH.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict) or not isinstance(parsed.get("regions"), dict):
                return None
            _SENSITIVITY_CACHE_STATE = (key, parsed)
            return copy.deepcopy(parsed)
    except (OSError, json.JSONDecodeError):
        return None


def _load_precomputed_status() -> dict[str, Any]:
    global _PRECOMPUTED_CACHE_STATE
    if not PRECOMPUTED_PATH.is_file():
        return {"available": False, "sha256": None, "regions": [], "valid_json": False}
    try:
        st = PRECOMPUTED_PATH.stat()
    except OSError:
        return {"available": False, "sha256": None, "regions": [], "valid_json": False}

    key = (str(PRECOMPUTED_PATH), st.st_mtime_ns, st.st_size)
    state = _PRECOMPUTED_CACHE_STATE
    if state is not None and state[0] == key:
        return copy.deepcopy(state[1])

    with _PRECOMPUTED_CACHE_LOCK:
        state = _PRECOMPUTED_CACHE_STATE
        if state is not None and state[0] == key:
            return copy.deepcopy(state[1])
        try:
            raw = PRECOMPUTED_PATH.read_bytes()
        except OSError:
            return {"available": False, "sha256": None, "regions": [], "valid_json": False}
        digest = hashlib.sha256(raw).hexdigest()
        try:
            parsed = json.loads(raw.decode("utf-8"))
            regions_obj = (
                parsed.get("regions")
                if isinstance(parsed, dict) and isinstance(parsed.get("regions"), dict)
                else parsed
            )
            valid = isinstance(regions_obj, dict) and len(regions_obj) > 0 and all(
                isinstance(v, dict) and "forecast" in v and "compare_2026" in v
                for v in regions_obj.values()
            )
            result = {
                "available": True,
                "sha256": digest,
                "regions": sorted(regions_obj.keys()) if valid else [],
                "valid_json": valid,
            }
        except Exception:
            result = {"available": True, "sha256": digest, "regions": [], "valid_json": False}
        _PRECOMPUTED_CACHE_STATE = (key, result)
        return copy.deepcopy(result)


_PRECOMPUTED_DATA_CACHE_STATE: tuple[tuple[str, int, int], dict[str, Any]] | None = None


def _load_precomputed_data() -> dict[str, Any] | None:
    """Return parsed built-in precomputed_2026.json keyed by region_id (mtime+size cached)."""
    global _PRECOMPUTED_DATA_CACHE_STATE
    if not PRECOMPUTED_PATH.is_file():
        return None
    try:
        st = PRECOMPUTED_PATH.stat()
    except OSError:
        return None
    key = (str(PRECOMPUTED_PATH), st.st_mtime_ns, st.st_size)
    state = _PRECOMPUTED_DATA_CACHE_STATE
    if state is not None and state[0] == key:
        return state[1]
    with _PRECOMPUTED_CACHE_LOCK:
        state = _PRECOMPUTED_DATA_CACHE_STATE
        if state is not None and state[0] == key:
            return state[1]
        try:
            parsed = json.loads(PRECOMPUTED_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        regions_obj = (
            parsed.get("regions")
            if isinstance(parsed, dict) and isinstance(parsed.get("regions"), dict)
            else parsed
        )
        if not isinstance(regions_obj, dict):
            return None
        _PRECOMPUTED_DATA_CACHE_STATE = (key, regions_obj)
        return regions_obj


def _lookup_precomputed_entry(region_id: str, region: dict[str, Any]) -> dict[str, Any] | None:
    """Return precomputed snapshot entry ONLY for unmodified built-in regions on default data."""
    if region.get("is_dynamic"):
        return None
    if DATA_PATH != ROOT_DIR / "data" / "regions_2026.json":
        return None
    pre = _load_precomputed_data()
    if not pre or region_id not in pre:
        return None
    entry = pre.get(region_id)
    if not isinstance(entry, dict):
        return None
    builtin = _load_regions_ref().get(region_id)
    if builtin is None or _region_input_key(region) != _region_input_key(builtin):
        return None
    return entry


def _req_cache_tuple(req: RerouteRequest) -> tuple[Any, ...]:
    caps_key = tuple(
        (nid, tuple(sorted((m, float(v)) for m, v in mdict.items())))
        for nid, mdict in sorted(req.node_caps.items())
    )
    return (
        int(req.water_drop_cm),
        int(req.early_warning_days),
        bool(req.storm_disruption),
        bool(req.allow_lighterage),
        bool(req.allow_winter_road),
        str(req.scenario),
        req.as_of_date,
        tuple(req.excluded_actions),
        caps_key,
        bool(req.pareto_mode),
        float(req.wind_speed_ms),
        float(req.wind_direction_deg),
        float(req.fuel_shortage_pct),
        int(req.vessel_breakdown_count),
        req.objective,
        req.max_budget_increase_pct,
        req.baseline_plan_id,
        bool(req.allow_aviation),
        bool(req.allow_partial_load),
        bool(req.allow_reallocation),
    )


def _cached_region_forecast(
    region_id: str,
    region: dict[str, Any],
    water_drop_cm: int,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    key = ("forecast", _artifact_version_key(), _region_input_key(region), region_id, int(water_drop_cm), as_of_date)
    hit, val = _compute_cache_get(key)
    if hit:
        return val
    if int(water_drop_cm) == 0 and as_of_date is None:
        pre_entry = _lookup_precomputed_entry(region_id, region)
        if pre_entry is not None and isinstance(pre_entry.get("forecast"), dict):
            fc = copy.deepcopy(pre_entry["forecast"])
            _compute_cache_set(key, fc)
            return copy.deepcopy(fc)
    fc = _build_forecast_or_422(region, water_drop_cm=water_drop_cm, as_of_date=as_of_date)
    _compute_cache_set(key, fc)
    return copy.deepcopy(fc)


def _explicit_forecast_for_request(region_id: str, region: dict[str, Any], req: RerouteRequest) -> dict[str, Any] | None:
    """Explicit ``as_of_date`` -> forecast issued on that date (422 on bad date).

    Without ``as_of_date`` the solver itself issues the ML v3 forecast on its decision date
    (``disruption_date - early_warning_days``), so requests with different lead days never share one forecast.
    """
    if req.as_of_date is None:
        return None
    return _cached_region_forecast(region_id, region, req.water_drop_cm, req.as_of_date)


_REROUTE_INFLIGHT_GUARD = threading.Lock()
_REROUTE_INFLIGHT_LOCKS: dict[Any, threading.Lock] = {}


def _reroute_key_lock(key: Any) -> threading.Lock:
    with _REROUTE_INFLIGHT_GUARD:
        lock = _REROUTE_INFLIGHT_LOCKS.get(key)
        if lock is None:
            if len(_REROUTE_INFLIGHT_LOCKS) >= 256:
                for stale_key in [k for k, lk in _REROUTE_INFLIGHT_LOCKS.items() if not lk.locked()]:
                    _REROUTE_INFLIGHT_LOCKS.pop(stale_key, None)
            lock = threading.Lock()
            _REROUTE_INFLIGHT_LOCKS[key] = lock
        return lock


def _cached_reroute_plan(
    region_id: str,
    region: dict[str, Any],
    req: RerouteRequest,
    *,
    with_counterfactuals: bool = True,
) -> ReroutePlan:
    ver = _artifact_version_key()
    reg_key = _region_input_key(region)
    req_key = _req_cache_tuple(req)
    key = ("reroute", ver, reg_key, region_id, req_key, bool(with_counterfactuals))
    hit, val = _compute_cache_get(key)
    if hit:
        return val
    with _reroute_key_lock(key):
        hit, val = _compute_cache_get(key)
        if hit:
            return val
        fc = _explicit_forecast_for_request(region_id, region, req)
        plan = solve_reroute(region, req, forecast=fc, with_counterfactuals=with_counterfactuals)
        _compute_cache_set(key, plan)
        if with_counterfactuals:
            cf_key = ("counterfactuals", ver, reg_key, region_id, req_key)
            _compute_cache_set(
                cf_key,
                CounterfactualReport(
                    region_id=plan.region_id,
                    scenario=plan.scenario,
                    base_summary=plan.summary,
                    fleet_metrics=plan.fleet_metrics,
                    levers=list(plan.counterfactuals),
                    shadow_prices=list(plan.shadow_prices),
                    provenance="MODEL",
                ),
            )
        return plan.model_copy(deep=True)


def _cached_counterfactuals(region_id: str, region: dict[str, Any], req: RerouteRequest) -> CounterfactualReport:
    key = ("counterfactuals", _artifact_version_key(), _region_input_key(region), region_id, _req_cache_tuple(req))
    hit, val = _compute_cache_get(key)
    if hit:
        return val
    if _req_cache_tuple(req) == _req_cache_tuple(RerouteRequest()):
        pre_entry = _lookup_precomputed_entry(region_id, region)
        if pre_entry is not None and isinstance(pre_entry.get("default_counterfactuals"), dict):
            report = CounterfactualReport(**pre_entry["default_counterfactuals"])
            _compute_cache_set(key, report)
            return report.model_copy(deep=True)
    fc = _explicit_forecast_for_request(region_id, region, req)
    report = compute_counterfactuals(region, req, forecast=fc)
    _compute_cache_set(key, report)
    return report.model_copy(deep=True)


def _cached_compare_2026(region_id: str, region: dict[str, Any]) -> dict[str, Any]:
    key = ("compare_2026", _artifact_version_key(), _region_input_key(region), region_id)
    hit, val = _compute_cache_get(key)
    if hit:
        return val
    pre_entry = _lookup_precomputed_entry(region_id, region)
    if pre_entry is not None and isinstance(pre_entry.get("compare_2026"), dict):
        res = copy.deepcopy(pre_entry["compare_2026"])
        _compute_cache_set(key, res)
        return copy.deepcopy(res)
    res = compare_2026_retrospective(region)
    _compute_cache_set(key, res)
    return copy.deepcopy(res)


def _season_meta(region: dict[str, Any], season: SeasonFilter) -> dict[str, Any]:
    spec = SEASON_SPECS[season]
    hist = region.get("historical_2026") or {}
    return {
        "season": season,
        "label_ru": spec["label_ru"],
        "corridor_kinds": spec["corridor_kinds"],
        "freeze_up_date": region.get("freeze_up_date") or hist.get("freeze_up_date"),
        "winter_road_open_date": region.get("winter_road_open_date") or hist.get("winter_road_open_date"),
        "dead_gap_days": (
            region.get("dead_gap_days")
            if region.get("dead_gap_days") is not None
            else hist.get("dead_gap_days")
        ),
    }


def _apply_season_to_forecast(
    fc: dict[str, Any], region: dict[str, Any], season: SeasonFilter
) -> dict[str, Any]:
    spec = SEASON_SPECS[season]
    out = dict(fc)
    out["season_filter"] = season
    out["season_meta"] = _season_meta(region, season)
    allowed_periods = spec["periods"]
    if allowed_periods is not None:
        filtered_nodes = []
        for node in fc.get("nodes", []):
            n_copy = dict(node)
            tl = [pt for pt in node.get("timeline", []) if pt.get("period") in allowed_periods]
            n_copy["timeline"] = tl or list(node.get("timeline", []))
            filtered_nodes.append(n_copy)
        out["nodes"] = filtered_nodes
    return out


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@app.get(
    "/api/health",
    response_model=HealthResponse,
    responses={503: {"model": ErrorResponse, "description": "Сервис деградирован или реестр недоступен"}},
)
def health() -> HealthResponse:
    regs = _load_all_regions()
    if len(regs) == 0:
        raise HTTPException(status_code=503, detail="Реестр регионов пуст")
    geo_ready = all(
        (
            get_dynamic_geojson(rid) is not None
            if r.get("is_dynamic")
            else (GEO_DIR / (r.get("geojson_file") or GEO_FILE_BY_REGION.get(rid, f"{rid}.geojson"))).is_file()
        )
        for rid, r in regs.items()
    )
    frontend_ready = (FRONTEND_DIR / "static_app" / "index.html").is_file() or (
        FRONTEND_DIR / "index.html"
    ).is_file()
    pre = _load_precomputed_status()
    model_bundle_sha256 = _cached_file_sha256(ML_BUNDLE_PATH)
    return HealthResponse(
        status="ok",
        version=CONTRACT_VERSION,
        regions_loaded=len(regs),
        geo_files_ready=geo_ready,
        frontend_ready=frontend_ready,
        ops_storage_ready=bool(_ops_db_available()),
        precomputed_loaded=bool(pre["available"] and pre["valid_json"]),
        precomputed_sha256=pre["sha256"],
        precomputed_regions=pre["regions"],
        model_bundle_sha256=model_bundle_sha256,
        applicability_boundaries_ru=list(APPLICABILITY_BOUNDARIES_RU),
    )


@app.get(
    "/api/provenance",
    response_model=ProvenanceResponse,
    responses={200: {"description": "Криптографический provenance артефактов модели и границы применимости"}},
)
def get_provenance() -> ProvenanceResponse:
    """Expose dynamic SHA-256 hashes of model/data artifacts and applicability boundaries."""
    pre = _load_precomputed_status()
    try:
        rel_bundle = ML_BUNDLE_PATH.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        rel_bundle = str(ML_BUNDLE_PATH)
    return ProvenanceResponse(
        contract_version=CONTRACT_VERSION,
        deployment_mode="STANDALONE_SHADOW_MODE",
        fgis_write_back=False,
        pdn_152fz_processed=False,
        offline_capable=True,
        model_bundle_path=rel_bundle,
        model_bundle_sha256=_cached_file_sha256(ML_BUNDLE_PATH),
        metrics_artifact_sha256=_cached_file_sha256(ML_METRICS_PATH),
        regions_dataset_sha256=_cached_file_sha256(DATA_PATH),
        precomputed_sha256=pre["sha256"],
        applicability_boundaries_title_ru=APPLICABILITY_BOUNDARIES_TITLE_RU,
        applicability_boundaries_ru=list(APPLICABILITY_BOUNDARIES_RU),
        provenance_legend_ru=dict(PROVENANCE_LEGEND_RU),
        provenance="MODEL",
    )


@app.get("/api/regions", response_model=list[RegionListItem])
def list_regions(
    season: SeasonFilter = Query(
        default="all",
        description="Сезонный фильтр: all | navigation | dead_gap | winter",
    ),
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for r in _load_all_regions().values():
        fleet_types = {f.get("type") for f in r.get("fleet", []) if isinstance(f, dict)}
        if season == "navigation" and not ({"RIVER_STANDARD", "LIGHTERAGE_BARGE"} & fleet_types):
            continue
        if season in ("winter", "winter_road") and "WINTER_ROAD" not in fleet_types:
            continue
        items.append(_region_list_item(r, season))
    return items


@app.get(
    "/api/regions/template/kolyma_2026",
    response_model=DropInRegionPayload,
    response_model_exclude_none=True,
    responses={200: {"description": "Готовый синтетический JSON-шаблон 3-го региона (Колымский бассейн)"}},
)
def get_kolyma_template() -> dict[str, Any]:
    """Return a physically accurate synthetic JSON template for the Kolyma basin (kolyma_2026)."""
    return build_kolyma_2026_template()


@app.post(
    "/api/regions/drop-in",
    response_model=DropInRegionResponse,
    responses={422: {"model": ErrorResponse, "description": "Некорректная JSON-конфигурация бассейна"}},
)
def post_dropin_region(payload: DropInRegionPayload) -> DropInRegionResponse:
    """Validate, register in session memory, forecast & optimize a new Arctic basin on-the-fly."""
    t_total = time.perf_counter()
    builtin_ids = set(_load_regions().keys())
    try:
        region_dict, geojson_dict = normalize_dropin_region(payload, builtin_ids)
        fc = build_region_forecast(region_dict, water_drop_cm=0)
        default_req = RerouteRequest(
            water_drop_cm=0,
            early_warning_days=14,
            storm_disruption=True,
            allow_lighterage=True,
            allow_winter_road=True,
            scenario="baseline",
        )
        t_solve = time.perf_counter()
        plan = solve_reroute(region_dict, default_req, forecast=fc, with_counterfactuals=True)
        solve_ms = round((time.perf_counter() - t_solve) * 1000.0, 2)
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=f"Ошибка конфигурации региона: {exc}") from exc

    register_dynamic_region(region_dict, geojson_dict)
    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    summary_item = RegionListItem.model_validate(_region_list_item(region_dict, "all"))
    return DropInRegionResponse.model_validate(
        {
            "region_id": region_dict["region_id"],
            "region_name": region_dict["name"],
            "short_name": region_dict["short_name"],
            "is_dynamic": True,
            "registered": True,
            "solve_time_ms": solve_ms,
            "total_time_ms": total_ms,
            "region_summary": summary_item,
            "forecast": fc,
            "plan": plan,
            "message_ru": (
                f"Бассейн «{region_dict['short_name']}» ({region_dict['region_id']}) подключён в сессию без правки кода; "
                f"прогноз и HiGHS MILP рассчитаны за {solve_ms:.1f} мс."
            ),
            "provenance": "MODEL",
        }
    )


@app.delete(
    "/api/regions/drop-in/{region_id}",
    response_model=DropInDeleteResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Динамический регион не найден"},
        422: {"model": ErrorResponse, "description": "Нельзя удалить встроенный эталонный регион"},
    },
)
def delete_dropin_region(region_id: str) -> DropInDeleteResponse:
    """Unload a dynamically added session region without touching built-in regions."""
    if region_id in _load_regions():
        raise HTTPException(
            status_code=422,
            detail=f"Встроенный эталонный регион '{region_id}' нельзя удалить из реестра",
        )
    removed = unregister_dynamic_region(region_id)
    if not removed:
        raise HTTPException(
            status_code=404,
            detail=f"Динамический регион '{region_id[:64]}' не найден в текущей сессии",
        )
    return DropInDeleteResponse(
        region_id=region_id,
        removed=True,
        remaining_dynamic_regions=list_dynamic_region_ids(),
    )


@app.get(
    "/api/plan/{region_id}",
    response_model=ReroutePlan,
    responses={404: {"model": ErrorResponse, "description": "Регион не найден"}},
)
def get_region_plan(
    region_id: str,
    scenario: Literal["baseline"] = Query(default="baseline"),
    water_drop_cm: int = Query(default=0, ge=0, le=120),
    early_warning_days: int = Query(default=14, ge=3, le=14),
) -> ReroutePlan:
    """Return HiGHS MILP reroute plan for any built-in or dynamically dropped-in region."""
    region = _get(region_id)
    req = RerouteRequest(
        water_drop_cm=water_drop_cm,
        early_warning_days=early_warning_days,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario=scenario,
    )
    # R4 #4: прогноз выпускается на дату решения (disruption − early_warning_days), а не на disruption − 14:
    # иначе при W≠14 план видел прогноз из будущего. Общий кеш с /reroute.
    return _cached_reroute_plan(region_id, region, req, with_counterfactuals=True)


@app.post(
    "/api/stress-test",
    response_model=StressTestResponse,
    responses={404: {"model": ErrorResponse, "description": "Регион не найден"}},
)
def post_stress_test(req: StressTestRequest) -> StressTestResponse:
    """Live interactive HiGHS MILP stress-test («Сломай наш план») across built-in & dynamic basins."""
    region = _get(req.region_id)
    return run_stress_test(region, req)


@app.post(
    "/api/regions/{region_id}/stress-test",
    response_model=StressTestResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Регион не найден"},
        422: {
            "model": ErrorResponse,
            "description": "Некорректные параметры стресс-теста или несовпадение region_id",
        },
    },
)
def post_region_stress_test(
    region_id: str,
    req: RegionStressTestRequest | None = None,
) -> StressTestResponse:
    """Path-scoped compatible alias for POST /api/stress-test («Сломай наш план»)."""
    payload = req or RegionStressTestRequest()
    if payload.region_id is not None and payload.region_id != region_id:
        raise HTTPException(
            status_code=422,
            detail=f"region_id в теле запроса ('{payload.region_id}') не совпадает с region_id в пути ('{region_id}')",
        )
    region = _get(region_id)
    full_req = StressTestRequest(
        region_id=region_id,
        depth_shift_cm=payload.depth_shift_cm,
        freeze_shift_days=payload.freeze_shift_days,
        aviation_tariff_pct=payload.aviation_tariff_pct,
        wind_speed_ms=payload.wind_speed_ms,
        wind_direction_deg=payload.wind_direction_deg,
        fuel_shortage_pct=payload.fuel_shortage_pct,
        vessel_breakdown_count=payload.vessel_breakdown_count,
        scenario=payload.scenario,
    )
    return run_stress_test(region, full_req)


def _resolve_baseline_plan_for_agent(region_id: str, scenario: str = "baseline") -> ReroutePlan:
    region = _get(region_id)
    req = RerouteRequest(
        water_drop_cm=0,
        early_warning_days=14,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario="baseline",
    )
    return _cached_reroute_plan(region_id, region, req, with_counterfactuals=False)


def _mcp_region_resolver(region_id: str) -> dict[str, Any] | None:
    regs = _load_regions_ref()
    if region_id in regs:
        return copy.deepcopy(regs[region_id])
    dynamic = get_dynamic_regions()
    if region_id in dynamic:
        return copy.deepcopy(dynamic[region_id])
    return None


def _mcp_baseline_plan_resolver(region_id: str, scenario: str = "baseline") -> ReroutePlan | None:
    region = _mcp_region_resolver(region_id)
    if region is None:
        return None
    req = RerouteRequest(
        water_drop_cm=0,
        early_warning_days=14,
        storm_disruption=True,
        allow_lighterage=True,
        allow_winter_road=True,
        scenario="baseline",
    )
    return _cached_reroute_plan(region_id, region, req, with_counterfactuals=False)


def _mcp_forecast_resolver(region_id: str, water_drop_cm: int = 0) -> dict[str, Any] | None:
    region = _mcp_region_resolver(region_id)
    if region is None:
        return None
    return _cached_region_forecast(region_id, region, int(water_drop_cm))


@app.post(
    "/api/whatif-agent",
    response_model=WhatIfAgentResponse,
    responses={404: {"model": ErrorResponse, "description": "Регион не найден"}},
)
def post_whatif_agent(req: WhatIfAgentRequest) -> WhatIfAgentResponse:
    """Agentic What-If advisor with optional LLM tool-calling and 100% offline deterministic NLU."""
    region = _get(req.region_id)
    all_regions = _load_all_regions()
    fc = _cached_region_forecast(req.region_id, region, 0)
    baseline_plan = _resolve_baseline_plan_for_agent(req.region_id, req.scenario)
    return run_whatif_agent(
        req,
        all_regions,
        _get,
        region=region,
        baseline_plan=baseline_plan,
        forecast=fc,
        region_resolver=_get,
        plan_resolver=_resolve_baseline_plan_for_agent,
        forecast_resolver=_mcp_forecast_resolver,
    )


def _load_mcp_module() -> Any:
    try:
        from backend import mcp_server  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Stateless MCP адаптер backend/mcp_server.py ещё не инициализирован",
        ) from exc
    return mcp_server


@app.get(
    "/api/mcp",
    response_model=McpDiscoveryResponse,
    responses={
        503: {"model": ErrorResponse, "description": "MCP адаптер недоступен"},
    },
)
def get_mcp_discovery() -> McpDiscoveryResponse:
    """Stateless MCP capability discovery endpoint (read-only tools, fgis_write_back=false)."""
    mcp_mod = _load_mcp_module()
    tools = list(getattr(mcp_mod, "MCP_TOOLS", []))
    server_info = dict(getattr(mcp_mod, "MCP_SERVER_INFO", {"name": "severny-zavoz-ai", "version": CONTRACT_VERSION}))
    return McpDiscoveryResponse(
        protocol="mcp-stateless-jsonrpc-2.0",
        endpoint="/api/mcp",
        stateless=True,
        fgis_write_back=False,
        server_info=server_info,
        tools_count=len(tools),
        tools=[McpToolSpec.model_validate(t) for t in tools],
    )


@app.post(
    "/api/mcp",
    responses={
        200: {"model": McpJsonRpcResponse, "description": "Stateless MCP JSON-RPC 2.0 ответ"},
        503: {"model": ErrorResponse, "description": "MCP адаптер недоступен"},
    },
)
def post_mcp_jsonrpc(req: McpJsonRpcRequest) -> JSONResponse:
    """Stateless MCP JSON-RPC 2.0 endpoint exposing 5 read-only dispatcher tools."""
    mcp_mod = _load_mcp_module()
    handler = getattr(mcp_mod, "handle_mcp_jsonrpc")
    payload = req.model_dump(exclude_none=True)
    result = handler(
        payload,
        region_resolver=_mcp_region_resolver,
        baseline_plan_resolver=_mcp_baseline_plan_resolver,
        region_list_provider=_load_all_regions,
        forecast_resolver=_mcp_forecast_resolver,
    )
    return JSONResponse(status_code=200, content=jsonable_encoder(result))


@app.get(
    "/api/regions/{region_id}/geo",
    response_model=GeoFeatureCollection,
    response_class=GeoJSONResponse,
    responses={
        404: {
            "description": "Регион или GeoJSON не найден",
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
        },
    },
)
def get_region_geo(
    region_id: str,
    season: SeasonFilter = Query(
        default="all",
        description="Сезонный фильтр GeoJSON-слоёв: all | navigation | dead_gap | winter",
    ),
) -> dict[str, Any]:
    region = _get(region_id)
    dyn_geo = get_dynamic_geojson(region_id)
    if dyn_geo is not None:
        data = copy.deepcopy(dyn_geo)
    else:
        geo_path = _resolve_geo_path(region_id, region)
        data = _load_geo_payload(geo_path)
    allowed_kinds = SEASON_SPECS[season]["geo_kinds"]
    if allowed_kinds is not None and isinstance(data.get("features"), list):
        data["features"] = [
            f for f in data["features"] if f.get("properties", {}).get("kind") in allowed_kinds
        ]
    data["season_filter"] = season
    data["season_meta"] = _season_meta(region, season)
    return data


def _build_forecast_or_422(
    region: dict[str, Any],
    water_drop_cm: int = 0,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    try:
        return build_region_forecast(region, water_drop_cm=water_drop_cm, as_of_date=as_of_date)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _resolve_shoals_sar_path(region_id: str) -> Path | None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", region_id):
        return None
    geo_root = GEO_DIR.resolve()
    candidates: list[str] = []
    mapped = SHOALS_SAR_FILE_BY_REGION.get(region_id)
    if mapped:
        candidates.append(mapped)
    candidates.append(f"{region_id}_shoals_sar.geojson")
    if region_id.endswith("_2026"):
        slug = region_id.removesuffix("_2026")
        if slug:
            candidates.append(f"{slug}_shoals_sar.geojson")
    for fname in candidates:
        cand = (geo_root / fname).resolve()
        try:
            cand.relative_to(geo_root)
        except ValueError:
            continue
        if cand.is_file():
            return cand
    return None


@app.get(
    "/api/regions/{region_id}/shoals-sar",
    response_model=ShoalsSarFeatureCollection,
    response_class=GeoJSONResponse,
    responses={
        200: {
            "description": "RFC 7946 полигоны обнажившихся отмелей Sentinel-1 SAR RTC (с пустым фоллбеком для новых регионов)",
            "content": {
                "application/geo+json": {
                    "schema": {"$ref": "#/components/schemas/ShoalsSarFeatureCollection"},
                }
            },
        },
    },
)
def get_region_shoals_sar(region_id: str) -> dict[str, Any]:
    """Serve static RFC 7946 Sentinel-1 SAR shoal overlays or a clean empty fallback for unseen regions."""
    sar_path = _resolve_shoals_sar_path(region_id)
    if sar_path is not None:
        data = _load_geo_payload(sar_path)
        features = data.get("features") if isinstance(data.get("features"), list) else []
        data["type"] = "FeatureCollection"
        data["region_id"] = region_id
        data["available"] = True
        data["features_count"] = len(features)
        data.setdefault("sensor", "Sentinel-1 SAR RTC (VV/VH)")
        data.setdefault("method", "2-stage local contrast (CPU)")
        data.setdefault("provenance", "FACT_SENTINEL1_SAR")
        return data
    safe_rid = re.sub(r"[^A-Za-z0-9_-]", "_", region_id)[:64] or "unknown"
    return {
        "type": "FeatureCollection",
        "name": f"{safe_rid}_shoals_sar",
        "region_id": safe_rid,
        "available": False,
        "features_count": 0,
        "sensor": "Sentinel-1 SAR RTC (VV/VH)",
        "method": "2-stage local contrast (CPU)",
        "note_ru": (
            f"Слой отмелей Sentinel-1 SAR для региона '{safe_rid}' не предвычислен; "
            "карта отображает штатные коридоры MILP без ошибок."
        ),
        "provenance": "MODEL",
        "features": [],
    }


@app.get(
    "/api/regions/{region_id}/operational-risk",
    responses={404: {"model": ErrorResponse, "description": "Регион не найден"}},
)
def get_region_operational_risk(
    region_id: str,
    as_of_date: str | None = Query(
        default=None,
        description="Дата расчёта YYYY-MM-DD (по умолчанию — текущая дата прогноза региона)",
    ),
) -> dict[str, Any]:
    """Строго причинный расчёт готовности автозимников (10/20/30 т) и 14-сут штормового риска лихтеровки."""
    from ml.forecast_model import _aggregate_freeze_up, _load_bundle_cached, _file_sig
    from ml.config import ARTIFACTS_DIR
    from ml.ice_road_model import predict_ice_road_readiness
    from ml.storm_risk import predict_storm_downtime_risk

    region = _get(region_id)
    hist = region.get("historical_2026") or {}
    eff_as_of = as_of_date or str(hist.get("default_as_of_date") or hist.get("disruption_date") or "2026-08-20")

    # Строго причинный прогноз даты ледостава (никогда не читаем будущий historical_2026.freeze_up_date).
    causal_freeze_p50: str | None = None
    bundle_sig = _file_sig(ARTIFACTS_DIR / "forecast_bundle_v3.joblib")
    if bundle_sig is not None:
        try:
            bundle, _ = _load_bundle_cached(bundle_sig)
            rivers = [str(n.get("river") or "") for n in region.get("nodes", []) if n.get("river")]
            causal_freeze_p50 = _aggregate_freeze_up(bundle, rivers, eff_as_of[:10], {}).get("p50")
        except Exception:
            causal_freeze_p50 = None

    bar_pids: list[str] = []
    non_bar_pids: list[str] = []
    for n in region.get("nodes", []):
        for s in n.get("route", []):
            pid = str(s.get("point_id") or "")
            if not pid:
                continue
            if str(s.get("kind", "")) == "bar":
                if pid not in bar_pids:
                    bar_pids.append(pid)
            elif pid not in non_bar_pids:
                non_bar_pids.append(pid)

    ice_road: dict[str, Any] | None = None
    if non_bar_pids or bar_pids:
        ice_pid = non_bar_pids[0] if non_bar_pids else bar_pids[0]
        try:
            ice_road = predict_ice_road_readiness(ice_pid, eff_as_of, freeze_up_date=causal_freeze_p50)
        except (ValueError, FileNotFoundError):
            ice_road = None

    storm_by_point: dict[str, dict[str, Any]] = {}
    for spid in (bar_pids or non_bar_pids[:1]):
        try:
            storm_by_point[spid] = predict_storm_downtime_risk(spid, eff_as_of)
        except (ValueError, FileNotFoundError):
            continue

    storm_risk: dict[str, Any] | None = None
    if storm_by_point:
        primary_pid = max(
            storm_by_point,
            key=lambda k: (
                float(storm_by_point[k].get("expected_storm_days_14d", 0.0)),
                float(storm_by_point[k].get("max_storm_prob_14d", 0.0)),
            ),
        )
        storm_risk = dict(storm_by_point[primary_pid])
        storm_risk["by_point"] = {
            k: {
                "point_id": v["point_id"],
                "river": v["river"],
                "observed_wind_ms": v["observed_wind_ms"],
                "observed_gust_ms": v["observed_gust_ms"],
                "expected_storm_days_14d": v["expected_storm_days_14d"],
                "max_storm_prob_14d": v["max_storm_prob_14d"],
            }
            for k, v in storm_by_point.items()
        }

    return {
        "region_id": region_id,
        "as_of_date": eff_as_of,
        "ice_road_readiness": ice_road,
        "storm_downtime_risk": storm_risk,
        "provenance": "MODEL",
    }


@app.get(
    "/api/regions/{region_id}/forecast",
    response_model=ForecastResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Регион не найден"},
        422: {"model": ErrorResponse, "description": "Некорректная дата as_of_date или параметры запроса"},
    },
)
def get_forecast(
    region_id: str,
    water_drop_cm: int = Query(default=0, ge=0, le=120),
    as_of_date: str | None = Query(default=None, description="Дата выпуска прогноза YYYY-MM-DD"),
    season: SeasonFilter = Query(
        default="all",
        description="Сезонный фильтр прогноза: all | navigation | dead_gap | winter",
    ),
) -> dict[str, Any]:
    region = _get(region_id)
    fc = _cached_region_forecast(region_id, region, water_drop_cm, as_of_date)
    payload = _apply_season_to_forecast(fc, region, season)
    payload["model_bundle_sha256"] = _cached_file_sha256(ML_BUNDLE_PATH)
    payload["applicability_boundaries_ru"] = list(APPLICABILITY_BOUNDARIES_RU)
    return payload


@app.get(
    "/api/regions/{region_id}/forecast-scrubber",
    response_model=ForecastScrubberResponse,
    responses={404: {"model": ErrorResponse, "description": "Регион или скраббер прогноза не найден"}},
)
def get_forecast_scrubber(region_id: str) -> dict[str, Any]:
    _get(region_id)
    payload = _load_scrubber_payload()
    if payload is None or region_id not in payload.get("regions", {}):
        raise HTTPException(
            status_code=404,
            detail=f"Скраббер прогноза для региона '{region_id[:64]}' не найден в data/forecast_scrubber_2026.json",
        )
    return payload["regions"][region_id]


@app.post(
    "/api/regions/{region_id}/reroute",
    response_model=ReroutePlan,
    responses={
        404: {"model": ErrorResponse, "description": "Регион или baseline_plan_id не найдены"},
        409: {"model": ErrorResponse, "description": "baseline_plan_id несопоставим (другой регион)"},
        422: {"model": ErrorResponse, "description": "Некорректные параметры запроса или as_of_date"},
        503: {"model": ErrorResponse, "description": "baseline_plan_id требует PostgreSQL-хранилища"},
    },
)
def post_reroute(
    region_id: str,
    req: RerouteRequest,
    season: SeasonFilter = Query(
        default="all",
        description="Сезонный фильтр мер плана: all | navigation | dead_gap | winter",
    ),
) -> ReroutePlan:
    region = _get(region_id)
    if req.has_sprint4_fields:
        # Sprint 4B: цель/бюджет/запреты видов транспорта. Прогноз — тот же выпуск, что у котировки и портфеля.
        from backend.ops.planning import solve_and_store_reroute

        fc = _request_forecast(region_id, region, req)
        plan = solve_and_store_reroute(region, req, fc)
        plan = _persist_plan_if_possible(region, plan, source="reroute")
    elif req.has_opt_in_overrides:
        fc = _request_forecast(region_id, region, req)
        plan = solve_reroute(region, req, forecast=fc, with_counterfactuals=True)
    else:
        plan = _cached_reroute_plan(region_id, region, req, with_counterfactuals=True)
    allowed_measures = SEASON_SPECS[season]["measure_types"]
    if allowed_measures is not None:
        filtered = [a for a in plan.actions if a.measure_type in allowed_measures]
        plan = plan.model_copy(update={"actions": filtered})
    return plan


def _request_forecast(region_id: str, region: dict[str, Any], req: RerouteRequest) -> dict[str, Any]:
    """Единый выпуск прогноза для reroute/overrides/quote/pareto: as_of_date запроса, иначе дата решения солвера.

    Для даты по умолчанию (дата срыва − 14 сут) используется предрасчитанный прогноз (тот же выпуск).
    """
    issue = req.as_of_date or _solver_decision_date(region, req).isoformat()
    default_issue = _solver_decision_date(region, RerouteRequest()).isoformat()
    if req.as_of_date is None and issue == default_issue:
        return _cached_region_forecast(region_id, region, req.water_drop_cm)
    return _cached_region_forecast(region_id, region, req.water_drop_cm, issue)


def _persist_plan_if_possible(region: dict[str, Any], plan: ReroutePlan, *, source: str) -> ReroutePlan:
    """Сохраняет неизменяемый план (plan_id, action_id). Без PostgreSQL план возвращается без plan_id."""
    try:
        from backend.ops.db import transaction as _ops_tx

        decision = plan.request.as_of_date or _solver_decision_date(region, plan.request).isoformat()
        dump = plan.model_dump(mode="json")
        with _ops_tx() as conn:
            pid, _ = ops_store.save_plan(
                conn,
                plan=dump,
                region_id=str(region["region_id"]),
                as_of_date=decision,
                request=plan.request.model_dump(mode="json"),
                model_version=_ops_model_version(),
                data_ver=_ops_data_version(region),
                forecast_issue_date=plan.forecast_issue_date,
                source=source,
                kind=source,
            )
        return plan.model_copy(update={"plan_id": pid})
    except StorageUnavailable:
        return plan


def _load_saved_plan(region_id: str, plan_id: str) -> ReroutePlan:
    row = ops_store.require_plan_row(plan_id)
    if row["region_id"] != region_id:
        raise OpsError(409, "baseline_incompatible", f"План '{plan_id[:64]}' относится к другому региону")
    return ReroutePlan.model_validate(row["plan"]).model_copy(update={"plan_id": plan_id})


@app.post(
    "/api/regions/{region_id}/hitl/quote",
    response_model=HitlQuoteResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Регион или plan_id не найдены"},
        503: {"model": ErrorResponse, "description": "PostgreSQL-хранилище LATCH недоступно"},
    },
)
def post_hitl_quote(region_id: str, req: HitlQuoteRequest) -> HitlQuoteResponse:
    """LATCH Phase 1 (quote): live HiGHS re-solve computing exact price of manual override & SHA-256.

    Sprint 4B: ``recommendation_id``/``plan_id`` без правок — котировка фиксирует именно сохранённый неизменяемый
    план (против его «До»); с правками — пересчёт от сохранённого плана, новый plan_id/hash."""
    region = _get(region_id)
    plan_id = req.plan_id
    rec_version: int | None = None
    if req.recommendation_id:
        from backend.ops.planning import get_recommendation

        rec = get_recommendation(req.recommendation_id)
        if rec["region_id"] != region_id:
            raise OpsError(409, "invalid_scope", "Рекомендация относится к другому региону")
        if plan_id and plan_id != rec["plan_id"]:
            raise OpsError(409, "plan_mismatch", "plan_id не совпадает с планом рекомендации")
        plan_id, rec_version = rec["plan_id"], int(rec["version"])
    has_overrides = bool(req.excluded_actions or req.node_caps)
    if plan_id and not has_overrides:
        from backend.ops.planning import comparison_baseline_row
        from solver.optimizer import quote_from_plans

        prop_row = ops_store.require_plan_row(plan_id)
        if prop_row["region_id"] != region_id:
            raise OpsError(409, "baseline_incompatible", f"План '{plan_id[:64]}' относится к другому региону")
        prop = ReroutePlan.model_validate(prop_row["plan"]).model_copy(update={"plan_id": plan_id})
        base_row = comparison_baseline_row(prop_row) if prop_row["source"] != "status_quo" else None
        base = ReroutePlan.model_validate(base_row["plan"]) if base_row else prop
        quote_raw = quote_from_plans(region, base, prop)
        issue = prop.forecast_issue_date
        as_of = ops_store.iso_date(prop_row["as_of_date"])
    else:
        saved_base: ReroutePlan | None = None
        if plan_id:
            saved_base = _load_saved_plan(region_id, plan_id)
            base_req = saved_base.request.model_copy(update={"excluded_actions": [], "node_caps": {}, "pareto_mode": False})
            baseline_plan = saved_base
        else:
            base_req = req.base_request()
            if base_req.has_sprint4_fields:
                from solver.optimizer import solve_objective_plan

                baseline_plan = solve_objective_plan(region, base_req, _request_forecast(region_id, region, base_req))
            else:
                baseline_plan = _cached_reroute_plan(region_id, region, base_req, with_counterfactuals=False)
        fc = _request_forecast(region_id, region, base_req)
        quote_raw = compute_hitl_quote(
            region,
            baseline_plan,
            excluded_actions=req.excluded_actions,
            node_caps=req.node_caps,
            scenario=req.scenario,
            forecast=fc,
            budget_baseline_plan=saved_base,
        )
        if plan_id or base_req.has_sprint4_fields:
            # Ручные правки к плану штаба — новый неизменяемый план (новый plan_id/hash) для повторного просмотра.
            quote_raw["quoted_plan"] = _persist_plan_if_possible(region, quote_raw["quoted_plan"], source="hitl_override")
        issue = str(fc.get("as_of_date")) if fc.get("as_of_date") else None
        as_of = base_req.as_of_date or issue
    record = _ops_create_quote(
        region_id,
        quote_raw,
        plan_id=getattr(quote_raw["quoted_plan"], "plan_id", None) or plan_id,
        recommendation_id=req.recommendation_id,
        as_of_date=as_of,
        recommendation_version=rec_version,
    )
    record["forecast_issue_date"] = issue
    return HitlQuoteResponse.model_validate(record)


@app.post(
    "/api/regions/{region_id}/hitl/commit",
    response_model=HitlCommitResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Регион или котировка LATCH не найдены"},
        409: {"model": ErrorResponse, "description": "Конфликт SHA-256 целостности плана LATCH"},
        422: {"model": ErrorResponse, "description": "Красный шлюз Anti-Approval-Fatigue: требуется причина и подтверждение"},
        503: {"model": ErrorResponse, "description": "PostgreSQL-хранилище LATCH недоступно"},
    },
)
def post_hitl_commit(region_id: str, req: HitlCommitRequest) -> HitlCommitResponse:
    """LATCH Phase 2–3 (approve SHA-256 -> idempotent commit): read-only Shadow Mode journal (PostgreSQL)."""
    _get(region_id)
    response = _ops_commit_quote(
        region_id,
        quote_id=req.quote_id,
        expected_plan_sha256=req.expected_plan_sha256,
        idempotency_key=req.idempotency_key,
        approved_by=req.approved_by,
        reason_code=req.reason_code,
        reason_text=req.reason_text,
        confirm_red_override=req.confirm_red_override,
    )
    return HitlCommitResponse.model_validate(response)


@app.get(
    "/api/regions/{region_id}/hitl/journal",
    response_model=HitlJournalResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Регион не найден"},
        503: {"model": ErrorResponse, "description": "PostgreSQL-хранилище LATCH недоступно"},
    },
)
def get_hitl_journal(region_id: str) -> HitlJournalResponse:
    """Return disputed-trips LATCH commit journal for a region (read-only Shadow Mode)."""
    _get(region_id)
    entries = ops_store.journal_entries(region_id, _HITL_JOURNAL_MAX_PER_REGION)
    return HitlJournalResponse(
        region_id=region_id,
        entries_count=len(entries),
        entries=[HitlJournalEntry.model_validate(e) for e in entries],
        fgis_write_back=False,
        provenance="MODEL",
    )


@app.post(
    "/api/regions/{region_id}/pareto",
    response_model=ParetoPortfolioResponse,
    responses={404: {"model": ErrorResponse, "description": "Регион не найден"}},
)
def post_pareto_portfolio(region_id: str, req: ParetoPortfolioRequest) -> ParetoPortfolioResponse:
    """Портфель стратегий. legacy_scenarios (по умолчанию) — прежние 4 стратегии QD-Rec;
    objectives — по одному плану на цель (max_delivery/min_cost/min_risk/balanced), с plan_id при наличии БД."""
    region = _get(region_id)
    base_req = req.base_request().model_copy(
        update={"excluded_actions": list(req.excluded_actions), "node_caps": {k: dict(v) for k, v in req.node_caps.items()}}
    )
    fc = _request_forecast(region_id, region, base_req)
    t0 = time.perf_counter()
    if req.portfolio_mode == "objectives":
        saved_base = _load_saved_plan(region_id, req.baseline_plan_id) if req.baseline_plan_id else None
        plans = compute_objective_portfolio(region, base_req, forecast=fc, baseline_plan=saved_base)
        plans = [_persist_plan_if_possible(region, pl, source="pareto_objectives") for pl in plans]
        legacy_req = base_req.model_copy(update={"objective": None, "max_budget_increase_pct": None, "baseline_plan_id": None})
        from solver.optimizer import _compute_plan_core

        reference = _compute_plan_core(region, legacy_req, forecast=fc, include_explain=False)
        strategies = objective_portfolio_strategies(plans, reference)
    else:
        strategies = compute_pareto_portfolio(region, base_req, forecast=fc)
    compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return ParetoPortfolioResponse(
        region_id=region_id,
        scenario=req.scenario,
        strategies=[ParetoStrategy.model_validate(s) for s in strategies],
        compute_ms=compute_ms,
        fgis_write_back=False,
        provenance="MODEL",
        portfolio_mode=req.portfolio_mode,
        forecast_issue_date=str(fc.get("as_of_date")) if fc.get("as_of_date") else None,
    )


@app.post(
    "/api/regions/{region_id}/counterfactuals",
    response_model=CounterfactualReport,
    responses={
        404: {"model": ErrorResponse, "description": "Регион не найден"},
        422: {"model": ErrorResponse, "description": "Некорректные параметры запроса или as_of_date"},
    },
)
def post_counterfactuals(region_id: str, req: RerouteRequest) -> CounterfactualReport:
    region = _get(region_id)
    return _cached_counterfactuals(region_id, region, req)


@app.get(
    "/api/regions/{region_id}/compare-2026",
    response_model=Compare2026Response,
    responses={404: {"model": ErrorResponse, "description": "Регион не найден"}},
)
def get_compare_2026(region_id: str) -> dict[str, Any]:
    region = _get(region_id)
    return _cached_compare_2026(region_id, region)


@app.get(
    "/api/regions/{region_id}/sensitivity",
    response_model=RegionSensitivityResponse,
    responses={404: {"model": ErrorResponse, "description": "Регион или сетка чувствительности не найдены"}},
)
def get_region_sensitivity(region_id: str) -> dict[str, Any]:
    region = _get(region_id)
    cached = _load_sensitivity_payload()
    if cached is not None and region_id in cached.get("regions", {}):
        entry = dict(cached["regions"][region_id])
        entry.setdefault("region_id", region_id)
        entry.setdefault("generated_at", str(cached.get("generated_at", datetime.now(timezone.utc).isoformat())))
        entry.setdefault("provenance", "MODEL")
        return entry

    # Universal on-the-fly fallback for any new region (cached in memory for dynamic basins)
    if region.get("is_dynamic"):
        cached_dyn = get_cached_dynamic_sensitivity(region_id)
        if cached_dyn is not None:
            return cached_dyn

    from scripts.benchmark_solver import run_benchmark_for_region

    entry = run_benchmark_for_region(region)
    entry["generated_at"] = datetime.now(timezone.utc).isoformat()
    if region.get("is_dynamic"):
        set_cached_dynamic_sensitivity(region_id, entry)
    return entry


def _validate_finite_range(
    val: Any,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_positive: bool = False,
) -> float:
    if not _is_finite_number(val):
        raise HTTPException(
            status_code=422,
            detail=f"Поле '{field_name}' должно быть конечным числом",
        )
    fval = float(val)
    if strict_positive and fval <= 0.0:
        raise HTTPException(
            status_code=422,
            detail=f"Поле '{field_name}' должно быть строго больше 0",
        )
    if min_val is not None and fval < min_val:
        raise HTTPException(
            status_code=422,
            detail=f"Поле '{field_name}' должно быть >= {min_val}",
        )
    if max_val is not None and fval > max_val:
        raise HTTPException(
            status_code=422,
            detail=f"Поле '{field_name}' должно быть <= {max_val}",
        )
    return fval


def _validate_simulate_region_payload(region: dict[str, Any]) -> None:
    """Validate arbitrary region payload types and physical bounds upfront so bad inputs return HTTP 422, never 500."""
    non_finite = _find_non_finite_paths(region)
    if non_finite:
        raise HTTPException(
            status_code=422,
            detail=f"Обнаружены некорректные нечисловые значения (NaN/Infinity/overflow): {', '.join(non_finite)}",
        )

    for str_key in ("region_id", "name"):
        val = region.get(str_key)
        if not isinstance(val, str) or not val.strip():
            raise HTTPException(
                status_code=422,
                detail=f"В конфигурации региона поле '{str_key}' должно быть непустой строкой",
            )

    if "year" in region and region["year"] is not None:
        yr = region["year"]
        if not _is_strict_int(yr) or yr < 1900 or yr > 2100:
            raise HTTPException(
                status_code=422,
                detail="Поле 'year' должно быть целым числом в диапазоне [1900, 2100]",
            )

    for opt_num in ("planned_tons", "delivered_fact_tons"):
        if region.get(opt_num) is not None:
            _validate_finite_range(region[opt_num], opt_num, min_val=0.0, max_val=1e9)

    for list_key in ("nodes", "fleet"):
        val = region.get(list_key)
        if not isinstance(val, list) or len(val) == 0 or not all(isinstance(item, dict) for item in val):
            raise HTTPException(
                status_code=422,
                detail=f"В конфигурации региона поле '{list_key}' должно быть непустым списком объектов",
            )

    for opt_dict_key in ("historical_2026", "carrier", "constraints", "navigation_constraints", "center"):
        val = region.get(opt_dict_key)
        if val is not None and not isinstance(val, dict):
            raise HTTPException(
                status_code=422,
                detail=f"Поле '{opt_dict_key}' должно быть JSON-объектом или null",
            )

    center = region.get("center")
    if isinstance(center, dict):
        if center.get("lat") is not None:
            _validate_finite_range(center["lat"], "center.lat", min_val=-90.0, max_val=90.0)
        if center.get("lon") is not None:
            _validate_finite_range(center["lon"], "center.lon", min_val=-180.0, max_val=180.0)

    hist = region.get("historical_2026")
    if isinstance(hist, dict):
        parsed_dates: dict[str, date] = {}
        for opt_str in (
            "storm_date",
            "disruption_type",
            "disruption_date",
            "disruption_label_ru",
            "freeze_up_date",
            "winter_road_open_date",
            "navigation_start_date",
        ):
            v = hist.get(opt_str)
            if v is not None and not isinstance(v, str):
                raise HTTPException(
                    status_code=422,
                    detail=f"Поле historical_2026.{opt_str} должно быть строкой или null",
                )
            if isinstance(v, str) and v.strip() and opt_str.endswith("_date"):
                try:
                    parsed_dates[opt_str] = date.fromisoformat(v.strip())
                except ValueError as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Поле historical_2026.{opt_str} должно быть корректной ISO-датой YYYY-MM-DD",
                    ) from exc

        if "freeze_up_date" in parsed_dates and "winter_road_open_date" in parsed_dates:
            if parsed_dates["winter_road_open_date"] < parsed_dates["freeze_up_date"]:
                raise HTTPException(
                    status_code=422,
                    detail="Дата открытия автозимника historical_2026.winter_road_open_date не может предшествовать freeze_up_date",
                )

        for gap_key in ("dead_gap_days", "climate_dead_gap_days", "logistics_cutoff_gap_days"):
            dg = hist.get(gap_key)
            if dg is not None and (not _is_strict_int(dg) or dg < 0 or dg > 3660):
                raise HTTPException(
                    status_code=422,
                    detail=f"Поле historical_2026.{gap_key} должно быть неотрицательным целым числом (<= 3660)",
                )

        for fact_num in (
            "fact_shortfall_tons",
            "fact_emergency_aviation_tons",
            "fact_emergency_aviation_flights",
            "fact_emergency_aviation_cost_mln_rub",
            "fact_emergency_winter_road_tons",
        ):
            if hist.get(fact_num) is not None:
                _validate_finite_range(hist[fact_num], f"historical_2026.{fact_num}", min_val=0.0, max_val=1e9)

    nav = region.get("navigation_constraints")
    if isinstance(nav, dict):
        if nav.get("under_keel_clearance_cm") is not None:
            _validate_finite_range(
                nav["under_keel_clearance_cm"], "navigation_constraints.under_keel_clearance_cm", min_val=0.0, max_val=200.0
            )
        if nav.get("cat1_perishable_aviation_share") is not None:
            _validate_finite_range(
                nav["cat1_perishable_aviation_share"],
                "navigation_constraints.cat1_perishable_aviation_share",
                min_val=0.0,
                max_val=1.0,
            )
        if nav.get("calm_navigation_recovery_share") is not None:
            _validate_finite_range(
                nav["calm_navigation_recovery_share"],
                "navigation_constraints.calm_navigation_recovery_share",
                min_val=0.0,
                max_val=1.0,
            )
        if nav.get("accelerate_cost_premium_pct") is not None:
            _validate_finite_range(
                nav["accelerate_cost_premium_pct"],
                "navigation_constraints.accelerate_cost_premium_pct",
                min_val=0.0,
                max_val=1000.0,
            )
        if nav.get("unmet_cat2_penalty_rub_per_ton") is not None:
            _validate_finite_range(
                nav["unmet_cat2_penalty_rub_per_ton"],
                "navigation_constraints.unmet_cat2_penalty_rub_per_ton",
                min_val=0.0,
                max_val=1e10,
            )

    carrier = region.get("carrier")
    if isinstance(carrier, dict):
        for rate_key in ("daily_operating_cost_rub", "demurrage_rate_rub_per_day"):
            if carrier.get(rate_key) is not None:
                _validate_finite_range(carrier[rate_key], f"carrier.{rate_key}", min_val=0.0, max_val=1e12)
        for v_key in ("affected_vessels_count", "total_arctic_fleet_vessels"):
            vv = carrier.get(v_key)
            if vv is not None and (not _is_strict_int(vv) or vv < 1 or vv > 100000):
                raise HTTPException(
                    status_code=422,
                    detail=f"Поле carrier.{v_key} должно быть целым числом в [1, 100000]",
                )
        for lf_key in ("base_load_factor_pct", "lighterage_load_factor_pct"):
            if carrier.get(lf_key) is not None:
                _validate_finite_range(carrier[lf_key], f"carrier.{lf_key}", min_val=0.0, max_val=100.0)

    for idx, node in enumerate(region["nodes"]):
        for sk in ("id", "name", "river"):
            sv = node.get(sk)
            if not isinstance(sv, str) or not sv.strip():
                raise HTTPException(
                    status_code=422,
                    detail=f"Поле nodes[{idx}].{sk} должно быть непустой строкой",
                )
        _validate_finite_range(node.get("lat"), f"nodes[{idx}].lat", min_val=-90.0, max_val=90.0)
        _validate_finite_range(node.get("lon"), f"nodes[{idx}].lon", min_val=-180.0, max_val=180.0)
        _validate_finite_range(
            node.get("normal_depth_cm"),
            f"nodes[{idx}].normal_depth_cm",
            strict_positive=True,
            max_val=100000.0,
        )
        if node.get("fact_2026_min_depth_cm") is not None:
            _validate_finite_range(
                node["fact_2026_min_depth_cm"],
                f"nodes[{idx}].fact_2026_min_depth_cm",
                min_val=0.0,
                max_val=100000.0,
            )
        _validate_finite_range(
            node.get("demand_cat1_tons"),
            f"nodes[{idx}].demand_cat1_tons",
            min_val=0.0,
            max_val=1e9,
        )
        _validate_finite_range(
            node.get("demand_cat2_tons"),
            f"nodes[{idx}].demand_cat2_tons",
            min_val=0.0,
            max_val=1e9,
        )
        for opt_tons in ("delivered_fact_tons", "delivered_fact_cat1_tons", "delivered_fact_cat2_tons"):
            if node.get(opt_tons) is not None:
                _validate_finite_range(node[opt_tons], f"nodes[{idx}].{opt_tons}", min_val=0.0, max_val=1e9)
        for opt_days in ("dead_gap_days", "logistics_cutoff_gap_days", "river_transit_days", "lighterage_transit_days"):
            if node.get(opt_days) is not None:
                _validate_finite_range(node[opt_days], f"nodes[{idx}].{opt_days}", min_val=0.0, max_val=3660.0)

    required_fleet_types = {"RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"}
    seen_fleet_types: set[str] = set()
    for idx, fitem in enumerate(region["fleet"]):
        ftype = fitem.get("type")
        if not isinstance(ftype, str) or not ftype.strip():
            raise HTTPException(
                status_code=422,
                detail=f"Поле fleet[{idx}].type должно быть непустой строкой",
            )
        seen_fleet_types.add(ftype)
        _validate_finite_range(
            fitem.get("tariff_rub_per_ton"),
            f"fleet[{idx}].tariff_rub_per_ton",
            strict_positive=True,
            max_val=1e10,
        )
        _validate_finite_range(
            fitem.get("capacity_tons"),
            f"fleet[{idx}].capacity_tons",
            strict_positive=True,
            max_val=1e8,
        )
        is_river_fleet = ftype in ("RIVER_STANDARD", "LIGHTERAGE_BARGE")
        if is_river_fleet or fitem.get("draft_loaded_cm") is not None:
            _validate_finite_range(
                fitem.get("draft_loaded_cm"),
                f"fleet[{idx}].draft_loaded_cm",
                min_val=0.0,
                max_val=10000.0,
                strict_positive=is_river_fleet,
            )
        for opt_draft in ("draft_empty_cm", "draft_hull_cm"):
            if fitem.get(opt_draft) is not None:
                _validate_finite_range(fitem[opt_draft], f"fleet[{idx}].{opt_draft}", min_val=0.0, max_val=10000.0)
        if is_river_fleet:
            empty_d = float(fitem.get("draft_empty_cm") or 0.0)
            loaded_d = float(fitem["draft_loaded_cm"])
            if loaded_d <= empty_d:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Поле fleet[{idx}].draft_loaded_cm ({loaded_d}) должно быть строго больше "
                        f"draft_empty_cm ({empty_d})"
                    ),
                )
            if fitem.get("draft_hull_cm") is not None and float(fitem["draft_hull_cm"]) <= empty_d:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Поле fleet[{idx}].draft_hull_cm ({fitem['draft_hull_cm']}) должно быть строго больше "
                        f"draft_empty_cm ({empty_d})"
                    ),
                )
        if fitem.get("max_seasonal_capacity_tons") is not None:
            _validate_finite_range(
                fitem["max_seasonal_capacity_tons"],
                f"fleet[{idx}].max_seasonal_capacity_tons",
                min_val=0.0,
                max_val=1e9,
            )
        if fitem.get("max_daily_flights") is not None:
            mdf = fitem["max_daily_flights"]
            if not _is_strict_int(mdf) or mdf < 1 or mdf > 100000:
                raise HTTPException(
                    status_code=422,
                    detail=f"Поле fleet[{idx}].max_daily_flights должно быть целым числом в [1, 100000]",
                )
        if fitem.get("cost_per_flight_rub") is not None:
            _validate_finite_range(
                fitem["cost_per_flight_rub"],
                f"fleet[{idx}].cost_per_flight_rub",
                strict_positive=True,
                max_val=1e12,
            )

    missing_fleet = sorted(required_fleet_types - seen_fleet_types)
    if missing_fleet:
        raise HTTPException(
            status_code=422,
            detail=f"В fleet отсутствуют обязательные типы транспорта: {', '.join(missing_fleet)}",
        )


def _strip_none_dict_keys(obj: Any) -> Any:
    """Recursively drop keys whose value is None from nested dicts while preserving lists."""
    if isinstance(obj, dict):
        return {k: _strip_none_dict_keys(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none_dict_keys(item) for item in obj]
    return obj


@app.post(
    "/api/simulate-region",
    response_model=SimulateRegionResponse,
    responses={422: {"model": ErrorResponse, "description": "Некорректная конфигурация произвольного региона"}},
)
def post_simulate_region(payload: SimulateRegionRequest) -> SimulateRegionResponse:
    """Universal region-agnostic simulation endpoint for arbitrary / unseen Arctic river regions."""
    region = payload.region
    if not isinstance(region, dict):
        raise HTTPException(status_code=422, detail="Поле region должно быть JSON-объектом")
    _validate_simulate_region_payload(region)
    region = _strip_none_dict_keys(region)
    try:
        fc = build_region_forecast(
            region,
            water_drop_cm=payload.request.water_drop_cm,
            as_of_date=payload.request.as_of_date,
        )
        plan = solve_reroute(
            region,
            payload.request,
            forecast=fc,
            with_counterfactuals=payload.with_counterfactuals,
        )
        return SimulateRegionResponse.model_validate(
            {
                "region_id": str(region["region_id"]),
                "region_name": str(region["name"]),
                "forecast": fc,
                "plan": plan,
                "provenance": "MODEL",
            }
        )
    except (
        AttributeError,
        InvalidOperation,
        KeyError,
        OverflowError,
        TypeError,
        ValueError,
        ValidationError,
        ZeroDivisionError,
    ) as exc:
        raise HTTPException(status_code=422, detail=f"Ошибка конфигурации региона: {exc}") from exc


@app.get(
    "/api/regions/{region_id}/export-contract",
    response_model=ExportContractResponse,
    responses={404: {"model": ErrorResponse, "description": "Регион не найден"}},
)
def get_export_contract(
    region_id: str,
    scenario: Literal["baseline"] = Query(default="baseline"),
    water_drop_cm: int = Query(default=0, ge=0, le=120),
    early_warning_days: int = Query(default=14, ge=3, le=14),
    allow_lighterage: bool = Query(default=True),
    allow_winter_road: bool = Query(default=True),
    storm_disruption: bool = Query(default=True),
) -> dict[str, Any]:
    region = _get(region_id)
    req = RerouteRequest(
        water_drop_cm=water_drop_cm,
        early_warning_days=early_warning_days,
        storm_disruption=storm_disruption,
        allow_lighterage=allow_lighterage,
        allow_winter_road=allow_winter_road,
        scenario=scenario,
    )
    # Forecast summary is issued on the plan's own decision date (disruption − early_warning_days).
    fc = _request_forecast(region_id, region, req)
    pl = _cached_reroute_plan(region_id, region, req, with_counterfactuals=True)
    return {
        "contract_version": CONTRACT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "deployment_mode": "STANDALONE_SHADOW_MODE",
        "fgis_modification_required": False,
        "standards": ["OpenAPI 3.1", "JSON Schema 2020-12", "GeoJSON (RFC 7946)", "CSV UTF-8 BOM"],
        "csv_export_columns": list(CSV_EXPORT_COLUMNS),
        "security_boundaries": {
            "pdn_152fz_processed": False,
            "fgis_write_back": False,
            "fstec_17_required_for_pilot": False,
            "closed_government_data_required": False,
            "offline_capable": True,
        },
        "update_schedule": {
            "hydrometeo_ingest": "Ежедневно 06:00 UTC (Open-Meteo Flood / GloFAS v4 + ERA5 + AllRivers)",
            "satellite_dzz_ingest": "Каждые 3–5 суток (Sentinel-2 L2A STAC Microsoft Planetary Computer — активный ДЗЗ-контур MNDWI 20 м для архивных постов)",
            "reroute_trigger": f"Пересчёт при disruption_probability >= {ALERT_THRESHOLD:.2f} (откалиброванный порог HIGH)",
        },
        "input_contract": {
            "required_fields": [
                "region_id",
                "nodes[].demand_cat1_tons",
                "nodes[].demand_cat2_tons",
                "fleet[].draft_loaded_cm",
                "fleet[].tariff_rub_per_ton",
            ],
            "closed_government_data_required": False,
        },
        "shadow_mode_roadmap": SHADOW_MODE_ROADMAP,
        "output_payload": {
            "region_id": region_id,
            "overall_risk_level": fc["overall_risk_level"],
            "overall_disruption_probability": fc["overall_disruption_probability"],
            "solver_backend": pl.solver_backend,
            "cat1_timely_pre_freeze_pct": pl.summary.cat1_timely_pre_freeze_pct,
            "fleet_metrics": to_dict(pl.fleet_metrics),
            "recommended_summary": to_dict(pl.summary),
            "solver_diagnostics": to_dict(pl.solver_diagnostics) if pl.solver_diagnostics is not None else None,
            "shadow_prices": [to_dict(sp) for sp in pl.shadow_prices],
            "rejected_measures": [to_dict(rm) for rm in pl.rejected_measures],
            "robustness": to_dict(pl.robustness) if pl.robustness is not None else None,
            "counterfactuals": [to_dict(c) for c in pl.counterfactuals],
            "data_sources": list(fc.get("metrics", {}).get("data_sources", [])),
            "recommended_actions_count": len(pl.actions),
            "recommended_actions": [to_dict(a) for a in pl.actions],
        },
    }


@app.get(
    "/api/regions/{region_id}/export-csv",
    response_class=CSVResponse,
    responses={
        200: {
            "description": "Штабная выгрузка плана корректировки в формате CSV UTF-8 BOM (разделитель ';')",
            "content": {
                "text/csv; charset=utf-8": {
                    "schema": {"type": "string", "format": "binary"},
                }
            },
        },
        404: {
            "description": "Регион не найден",
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
        },
    },
)
def get_export_csv(
    region_id: str,
    scenario: Literal["baseline"] = Query(default="baseline"),
    water_drop_cm: int = Query(default=0, ge=0, le=120),
    early_warning_days: int = Query(default=14, ge=3, le=14),
    allow_lighterage: bool = Query(default=True),
    allow_winter_road: bool = Query(default=True),
    storm_disruption: bool = Query(default=True),
    season: SeasonFilter = Query(
        default="all",
        description="Сезонный фильтр выгрузки CSV: all | navigation | dead_gap | winter",
    ),
) -> CSVResponse:
    region = _get(region_id)
    req = RerouteRequest(
        water_drop_cm=water_drop_cm,
        early_warning_days=early_warning_days,
        storm_disruption=storm_disruption,
        allow_lighterage=allow_lighterage,
        allow_winter_road=allow_winter_road,
        scenario=scenario,
    )
    pl = _cached_reroute_plan(region_id, region, req, with_counterfactuals=False)
    allowed_measures = SEASON_SPECS[season]["measure_types"]
    actions = (
        [a for a in pl.actions if a.measure_type in allowed_measures]
        if allowed_measures is not None
        else pl.actions
    )
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";", lineterminator="\n")
    writer.writerow(CSV_EXPORT_COLUMNS)
    for a in actions:
        writer.writerow(
            [
                _csv_safe(v)
                for v in (
                    region_id,
                    a.node_name,
                    a.river,
                    a.measure_type,
                    a.cargo_category,
                    a.tons,
                    a.cost_mln_rub,
                    a.lead_time_days,
                    a.physical_depth_cm,
                    a.required_draft_cm,
                    a.provenance,
                    a.explanation_ru,
                )
            ]
        )
    safe_rid = re.sub(r"[^A-Za-z0-9_-]", "_", region_id)
    suffix = f"_{season}" if season != "all" else ""
    payload = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return CSVResponse(
        content=payload,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_rid}_{scenario}{suffix}_plan.csv"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post("/api/validate-contract", response_model=ContractValidationResponse)
def validate_contract(payload: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add_check(rule: str, passed: bool, detail: str) -> None:
        checks.append({"rule": rule, "passed": bool(passed), "detail": detail})

    cv = payload.get("contract_version")
    add_check(
        "contract_version",
        isinstance(cv, str) and bool(_SEMVER_RE.fullmatch(cv.strip())),
        f"Версия контракта: {cv!r} (ожидается SemVer X.Y.Z)",
    )

    add_check(
        "deployment_mode",
        payload.get("deployment_mode") == "STANDALONE_SHADOW_MODE",
        f"Режим: {payload.get('deployment_mode')!r} (ожидается STANDALONE_SHADOW_MODE)",
    )

    add_check(
        "fgis_isolation",
        payload.get("fgis_modification_required") is False,
        f"fgis_modification_required = {payload.get('fgis_modification_required')!r} (обязательно false)",
    )

    sb = payload.get("security_boundaries")
    sb_violations: list[str] = []
    if not isinstance(sb, dict):
        sb_violations.append("отсутствует объект security_boundaries")
    else:
        expected_sb = (
            ("pdn_152fz_processed", False),
            ("fgis_write_back", False),
            ("fstec_17_required_for_pilot", False),
            ("closed_government_data_required", False),
            ("offline_capable", True),
        )
        for key, expected_val in expected_sb:
            actual = sb.get(key)
            if actual is not expected_val:
                sb_violations.append(f"{key}={actual!r} (обязательно {str(expected_val).lower()})")
    add_check(
        "security_boundaries",
        len(sb_violations) == 0,
        (
            "Границы безопасности соблюдены: pdn_152fz_processed=false, fgis_write_back=false, offline_capable=true"
            if not sb_violations
            else f"Нарушения security_boundaries: {', '.join(sb_violations)}"
        ),
    )

    ic = payload.get("input_contract")
    add_check(
        "no_closed_gov_data",
        isinstance(ic, dict) and ic.get("closed_government_data_required") is False,
        "Закрытые ведомственные данные не требуются (input_contract.closed_government_data_required = false)",
    )

    us = payload.get("update_schedule")
    us_ok = isinstance(us, dict) and all(
        isinstance(us.get(k), str) and bool(us[k].strip())
        for k in ("hydrometeo_ingest", "satellite_dzz_ingest", "reroute_trigger")
    )
    add_check(
        "update_schedule_present",
        us_ok,
        "Регламент обновления данных задан (update_schedule)" if us_ok else "Отсутствует или некорректен блок update_schedule",
    )

    non_finite = _find_non_finite_paths(payload)
    add_check(
        "finite_numeric_values",
        len(non_finite) == 0,
        (
            "Все числовые поля конечны (без NaN/Infinity)"
            if not non_finite
            else f"Обнаружены некорректные нечисловые значения (NaN/Infinity): {', '.join(non_finite)}"
        ),
    )

    op = payload.get("output_payload")
    has_op = isinstance(op, dict)
    rid = op.get("region_id") if has_op else None
    risk_lvl = op.get("overall_risk_level") if has_op else None
    op_ok = (
        has_op
        and isinstance(rid, str)
        and bool(rid.strip())
        and isinstance(risk_lvl, str)
        and risk_lvl in VALID_RISK_LEVELS
    )
    add_check(
        "output_payload_present",
        op_ok,
        (
            f"output_payload.region_id = {rid!r}, overall_risk_level = {risk_lvl!r}"
            if op_ok
            else f"Некорректный output_payload: region_id={rid!r}, overall_risk_level={risk_lvl!r}"
        ),
    )

    prob = op.get("overall_disruption_probability") if has_op else None
    prob_ok = _is_finite_number(prob) and 0.0 <= float(prob) <= 1.0
    add_check(
        "probability_bounds",
        prob_ok,
        f"overall_disruption_probability = {prob!r} (должно быть конечным числом в [0, 1], не bool)",
    )

    summary = op.get("recommended_summary") if has_op else None
    summary_errors: list[str] = []
    cat1_pct = summary.get("cat1_completion_pct") if isinstance(summary, dict) else None
    if not isinstance(summary, dict):
        summary_errors.append("отсутствует recommended_summary")
    else:
        if not (_is_finite_number(cat1_pct) and 99.0 <= float(cat1_pct) <= 100.0):
            summary_errors.append(f"cat1_completion_pct={cat1_pct!r} (ожидается число в [99.0, 100.0])")
        for num_field in (
            "total_planned_tons",
            "delivered_tons",
            "completion_pct",
            "cat1_planned_tons",
            "cat1_delivered_tons",
            "cat1_timely_pre_freeze_tons",
            "cat1_timely_pre_freeze_pct",
            "total_cost_mln_rub",
            "lighterage_tons",
            "winter_road_tons",
            "aviation_tons",
            "aviation_flights_count",
        ):
            if num_field in summary:
                val = summary[num_field]
                if not _is_finite_number(val) or float(val) < 0.0:
                    summary_errors.append(f"recommended_summary.{num_field}={val!r}")
        gc = summary.get("groundings_count")
        if "groundings_count" not in summary or not _is_strict_int(gc) or gc != 0:
            summary_errors.append(
                f"recommended_summary.groundings_count={gc!r} (обязательно целое 0)"
            )
    if has_op:
        sdiag = op.get("solver_diagnostics")
        if not isinstance(sdiag, dict):
            summary_errors.append("output_payload.solver_diagnostics отсутствует или не является объектом")
        else:
            if sdiag.get("mandate_guard_passed") is not True:
                summary_errors.append(
                    f"solver_diagnostics.mandate_guard_passed={sdiag.get('mandate_guard_passed')!r} (обязательно true)"
                )
            dgc = sdiag.get("groundings_count")
            if "groundings_count" not in sdiag or not _is_strict_int(dgc) or dgc != 0:
                summary_errors.append(f"solver_diagnostics.groundings_count={dgc!r} (обязательно целое 0)")
    add_check(
        "411fz_cat1_priority",
        len(summary_errors) == 0,
        (
            f"Исполнение 1-й категории 411-ФЗ: {cat1_pct}% (порог [99%, 100%], 0 посадок на мель, MandateGuard PASS)"
            if not summary_errors
            else f"Нарушения recommended_summary / 411-ФЗ: {', '.join(summary_errors[:_MAX_ERROR_DETAILS])}"
        ),
    )

    actions = op.get("recommended_actions") if has_op else None
    action_errors: list[str] = []
    if not isinstance(summary, dict) or summary.get("provenance") not in VALID_PROVENANCE:
        action_errors.append(
            f"recommended_summary.provenance={summary.get('provenance')!r}"
            if isinstance(summary, dict)
            else "recommended_summary отсутствует"
        )

    if not isinstance(actions, list) or len(actions) == 0:
        action_errors.append("пустой или отсутствующий список recommended_actions")
    elif len(actions) > _MAX_ACTIONS_VALIDATE:
        action_errors.append(f"превышен лимит recommended_actions ({len(actions)} > {_MAX_ACTIONS_VALIDATE})")
    else:
        if has_op and "recommended_actions_count" in op:
            cnt = op["recommended_actions_count"]
            if not _is_strict_int(cnt) or cnt != len(actions):
                action_errors.append(
                    f"recommended_actions_count={cnt!r} != len(recommended_actions)={len(actions)}"
                )

        for idx, act in enumerate(actions):
            if len(action_errors) >= _MAX_ERROR_DETAILS:
                break
            if not isinstance(act, dict):
                action_errors.append(f"actions[{idx}] не является объектом")
                continue
            prov = act.get("provenance")
            if prov not in VALID_PROVENANCE:
                action_errors.append(f"actions[{idx}].provenance={prov!r}")
            mtype = act.get("measure_type")
            if mtype not in VALID_MEASURE_TYPES:
                action_errors.append(f"actions[{idx}].measure_type={mtype!r}")
            cat = act.get("cargo_category")
            if not _is_strict_int(cat) or cat not in (1, 2, 3):
                action_errors.append(f"actions[{idx}].cargo_category={cat!r}")
            tons = act.get("tons")
            if not _is_finite_number(tons) or float(tons) <= 0.0:
                action_errors.append(f"actions[{idx}].tons={tons!r} (должно быть > 0)")
            cost = act.get("cost_mln_rub")
            if not _is_finite_number(cost) or float(cost) < 0.0:
                action_errors.append(f"actions[{idx}].cost_mln_rub={cost!r} (должно быть >= 0)")
            lead = act.get("lead_time_days")
            if lead is not None and (not _is_finite_number(lead) or float(lead) < 0.0):
                action_errors.append(f"actions[{idx}].lead_time_days={lead!r}")
            phys_depth = act.get("physical_depth_cm", 0)
            req_draft = act.get("required_draft_cm", 0)
            ukc = act.get("under_keel_clearance_cm", 0)
            if not _is_finite_number(phys_depth) or float(phys_depth) < 0.0:
                action_errors.append(f"actions[{idx}].physical_depth_cm={phys_depth!r}")
            elif not _is_finite_number(req_draft) or float(req_draft) < 0.0:
                action_errors.append(f"actions[{idx}].required_draft_cm={req_draft!r}")
            elif not _is_finite_number(ukc) or float(ukc) < 0.0:
                action_errors.append(f"actions[{idx}].under_keel_clearance_cm={ukc!r}")
            else:
                if mtype in RIVER_MEASURE_TYPES and float(req_draft) <= 0.0:
                    action_errors.append(f"actions[{idx}].required_draft_cm={req_draft!r} для речной меры")
                # required_draft_cm already represents passable depth (incl. under_keel_clearance_cm)
                if (mtype in RIVER_MEASURE_TYPES or float(req_draft) > 0.0) and float(phys_depth) < float(req_draft):
                    action_errors.append(
                        f"actions[{idx}] нарушение осадки: physical_depth_cm={phys_depth} < required_draft_cm={req_draft}"
                    )
                ret_depth = act.get("return_depth_cm")
                req_empty = act.get("required_empty_draft_cm")
                if mtype in RIVER_MEASURE_TYPES:
                    if not _is_finite_number(req_empty) or float(req_empty) <= 0.0:
                        action_errors.append(
                            f"actions[{idx}].required_empty_draft_cm={req_empty!r} (обязательно > 0 для речной меры)"
                        )
                    elif not _is_finite_number(ret_depth) or float(ret_depth) < float(req_empty):
                        action_errors.append(
                            f"actions[{idx}] нарушение осадки порожнего возврата: "
                            f"return_depth_cm={ret_depth!r} < required_empty_draft_cm={req_empty!r}"
                        )
                else:
                    if ret_depth is not None and (not _is_finite_number(ret_depth) or float(ret_depth) < 0.0):
                        action_errors.append(f"actions[{idx}].return_depth_cm={ret_depth!r}")
                    elif req_empty is not None and (not _is_finite_number(req_empty) or float(req_empty) < 0.0):
                        action_errors.append(f"actions[{idx}].required_empty_draft_cm={req_empty!r}")
                    elif (
                        _is_finite_number(req_empty)
                        and float(req_empty) > 0.0
                        and (not _is_finite_number(ret_depth) or float(ret_depth) < float(req_empty))
                    ):
                        action_errors.append(
                            f"actions[{idx}] нарушение осадки порожнего возврата: "
                            f"return_depth_cm={ret_depth!r} < required_empty_draft_cm={req_empty!r}"
                        )

    add_check(
        "actions_and_provenance",
        len(action_errors) == 0,
        (
            f"Проверено мер: {len(actions) if isinstance(actions, list) else 0}; все provenance, объёмы, тарифы и осадки валидны"
            if not action_errors
            else f"Нарушения actions/provenance: {', '.join(action_errors[:_MAX_ERROR_DETAILS])}"
        ),
    )

    errors = [c["detail"] for c in checks if not c["passed"]]
    return {
        "valid": len(errors) == 0,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
        "errors": errors,
    }


def _resolve_sentinel_json_path(region_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", region_id):
        raise HTTPException(status_code=404, detail=f"Артефакт ДЗЗ для региона '{region_id[:64]}' не найден")
    if region_id == "evenkia_2026":
        if not SENTINEL_EVENKIA_DATA_PATH.is_file():
            raise HTTPException(
                status_code=404,
                detail="Артефакт ДЗЗ data/sentinel_evenkia_2026.json не найден",
            )
        return SENTINEL_EVENKIA_DATA_PATH
    data_root = (ROOT_DIR / "data").resolve()
    candidate = (data_root / f"sentinel_{region_id}.json").resolve()
    try:
        candidate.relative_to(data_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Артефакт ДЗЗ не найден") from exc
    if not candidate.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Артефакт ДЗЗ data/sentinel_{region_id}.json не найден",
        )
    return candidate


@app.get(
    "/api/sentinel/evenkia_2026",
    response_model=SentinelEvenkiaResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Артефакт Sentinel-2 ДЗЗ не найден"},
        500: {"model": ErrorResponse, "description": "Повреждён артефакт Sentinel-2 ДЗЗ"},
    },
)
def get_sentinel_evenkia_2026() -> dict[str, Any]:
    return get_sentinel_by_region("evenkia_2026")


@app.get(
    "/api/sentinel/evenkia_2026/image",
    response_class=PNGFileResponse,
    responses={
        200: {
            "description": "Сравнительный снимок Sentinel-2 (паводок vs межень, Нижняя Тунгуска)",
            "content": {
                "image/png": {
                    "schema": {"type": "string", "format": "binary"},
                }
            },
        },
        404: {
            "description": "Изображение Sentinel-2 не найдено",
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
        },
    },
)
def get_sentinel_evenkia_2026_image() -> FileResponse:
    return get_sentinel_by_region_image("evenkia_2026")


@app.get(
    "/api/sentinel/{region_id}",
    response_model=SentinelEvenkiaResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Артефакт Sentinel-2 ДЗЗ для региона не найден"},
        500: {"model": ErrorResponse, "description": "Повреждён артефакт Sentinel-2 ДЗЗ"},
    },
)
def get_sentinel_by_region(region_id: str) -> dict[str, Any]:
    region = _get(region_id)
    if not region.get("sentinel_available", False):
        raise HTTPException(
            status_code=404,
            detail=f"Спутниковый контур Sentinel-2 ДЗЗ не активирован для региона '{region_id[:64]}'",
        )
    json_path = _resolve_sentinel_json_path(region_id)
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Повреждён артефакт ДЗЗ для региона '{region_id[:64]}'",
        ) from exc


@app.get(
    "/api/sentinel/{region_id}/image",
    response_class=PNGFileResponse,
    responses={
        200: {
            "description": "Сравнительный снимок Sentinel-2 для указанного региона",
            "content": {
                "image/png": {
                    "schema": {"type": "string", "format": "binary"},
                }
            },
        },
        404: {
            "description": "Изображение Sentinel-2 для региона не найдено",
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
        },
    },
)
def get_sentinel_by_region_image(region_id: str) -> FileResponse:
    meta = get_sentinel_by_region(region_id)
    if region_id == "evenkia_2026":
        if not SENTINEL_EVENKIA_IMAGE_PATH.is_file():
            raise HTTPException(
                status_code=404,
                detail="Изображение ДЗЗ docs/assets/sentinel_evenkia_compare.png не найдено",
            )
        return FileResponse(str(SENTINEL_EVENKIA_IMAGE_PATH), media_type="image/png")
    rel_img = str(meta.get("repo_image_path", "")).strip()
    if not rel_img:
        raise HTTPException(status_code=404, detail="Путь к изображению ДЗЗ не указан")
    root_resolved = ROOT_DIR.resolve()
    candidate = (root_resolved / rel_img).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Некорректный путь к изображению ДЗЗ") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Изображение ДЗЗ {rel_img} не найдено")
    return FileResponse(str(candidate), media_type="image/png")


def _resolve_sentinel_shoals_path(region_id: str, meta: dict[str, Any]) -> Path:
    geo_root = GEO_DIR.resolve()
    rel = str(
        meta.get("shoals_geojson_path")
        or (meta.get("sar_radar", {}) if isinstance(meta.get("sar_radar"), dict) else {}).get(
            "shoals_geojson_path", ""
        )
        or ""
    ).strip()
    if rel:
        candidate = (ROOT_DIR.resolve() / rel).resolve()
        try:
            candidate.relative_to(geo_root)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Некорректный путь к SAR GeoJSON отмелей") from exc
        if candidate.is_file():
            return candidate
    stem = region_id.split("_")[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", stem):
        raise HTTPException(status_code=404, detail="SAR GeoJSON отмелей не найден")
    fallback = (geo_root / f"{stem}_shoals_sar.geojson").resolve()
    try:
        fallback.relative_to(geo_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="SAR GeoJSON отмелей не найден") from exc
    if not fallback.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Артефакт SAR-отмелей data/geo/{stem}_shoals_sar.geojson не найден",
        )
    return fallback


@app.get(
    "/api/sentinel/{region_id}/shoals",
    response_model=SarShoalsFeatureCollection,
    response_class=GeoJSONResponse,
    responses={
        404: {
            "description": "SAR GeoJSON отмелей для региона не найден",
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
        },
        500: {
            "description": "Повреждён SAR GeoJSON отмелей",
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
        },
    },
)
def get_sentinel_by_region_shoals(region_id: str) -> dict[str, Any]:
    meta = get_sentinel_by_region(region_id)
    shoals_path = _resolve_sentinel_shoals_path(region_id, meta)
    return _load_geo_payload(shoals_path)


_include_ops_router()

FRONTEND_STATIC_APP = FRONTEND_DIR / "static_app"

if FRONTEND_STATIC_APP.exists():
    if (FRONTEND_STATIC_APP / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_STATIC_APP / "assets")), name="assets")
    if (FRONTEND_STATIC_APP / "map").exists():
        app.mount("/map", StaticFiles(directory=str(FRONTEND_STATIC_APP / "map")), name="map")

    @app.middleware("http")
    async def add_static_cache_headers(request: Request, call_next):
        response = await call_next(request)
        p = request.url.path
        if response.status_code == 200 and (p.startswith("/assets/") or p.startswith("/map/tiles/")):
            response.headers.setdefault("Cache-Control", "public, max-age=604800, immutable")
        return response
elif FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get(
    "/",
    response_class=HTMLResponse,
    responses={
        200: {
            "description": "Веб-интерфейс дашборда (HTML)",
            "content": {"text/html": {"schema": {"type": "string"}}},
        },
        404: {
            "description": "Интерфейс не найден",
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
        },
    },
)
def serve_index() -> Response:
    static_index = FRONTEND_STATIC_APP / "index.html"
    if static_index.is_file():
        return FileResponse(str(static_index), media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})
    index_file = FRONTEND_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file), media_type="text/html; charset=utf-8")
    raise HTTPException(status_code=404, detail="Интерфейс frontend/static_app/index.html не найден")
