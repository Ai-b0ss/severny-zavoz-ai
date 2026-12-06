"""Pydantic DTO Оперативного штаба (Sprint 4B). Все попадают в OpenAPI.

Соглашения: даты симуляции — ``YYYY-MM-DD``; реальные события ``*_at`` — UTC ISO с ``Z``;
null = нет данных (причина в ``coverage``/``reason_ru``), NaN/Inf запрещены; проценты 0..100,
вероятности 0..1, деньги ``*_mln_rub``, масса ``*_tons``.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from solver.models import Objective, RerouteRequest

Coverage = Literal["available", "partial", "no_data"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL", "UNKNOWN"]
FleetType = Literal["RIVER_STANDARD", "LIGHTERAGE_BARGE", "WINTER_ROAD", "AVIATION_AN26"]
DisplayProfile = Literal["dryCargo", "tanker", "pusherBarge", "barge", "truck", "an26"]
AlertType = Literal["forecast", "logistics", "technical"]
AlertStatus = Literal["detected", "reviewed", "decision_made", "resolved"]
JobKind = Literal["forecast_inference", "optimization", "model_training"]
JobStatus = Literal["queued", "running", "succeeded", "failed"]
RecommendationStatus = Literal["proposed", "accepted", "rejected"]


class OpsErrorResponse(BaseModel):
    detail: str
    error_code: str | None = None


class FieldCoverage(BaseModel):
    coverage: Coverage
    reason_ru: str | None = None
    source: str | None = None


class Page(BaseModel):
    next_cursor: str | None = None
    limit: int


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

class ReferenceSegment(BaseModel):
    segment_id: str
    name_ru: str
    river: str
    kind: str
    node_ids: list[str]
    point_id: str | None = None
    lat: float | None = None
    lon: float | None = None
    coordinates_source: str | None = None
    normal_depth_cm: float | None = None
    bulletin_river: str | None = None
    bulletin_section: str | None = None
    transit_offset_days: int | None = None
    depth_observations_available: bool
    provenance: str


class ReferenceNode(BaseModel):
    node_id: str
    name: str
    river: str
    lat: float
    lon: float
    population: int | None = None
    demand_cat1_tons: float
    demand_cat2_tons: float
    delivered_fact_tons: float | None = None
    delivered_fact_cat1_tons: float | None = None
    delivered_fact_cat2_tons: float | None = None
    available_facts: list[str]
    segment_ids: list[str]
    hydropost_status: str | None = None
    cargo_ready_date: str | None = None
    river_transit_days: int | None = None
    lighterage_transit_days: int | None = None
    field_provenance: dict[str, str] = Field(default_factory=dict)
    provenance: str


class ReferenceStation(BaseModel):
    station_id: str
    name: str
    river: str
    kind: Literal["water_level_post", "discharge_point"]
    variables: list[Literal["water_level_cm", "discharge_m3s"]]
    lat: float | None = None
    lon: float | None = None
    segment_ids: list[str] = Field(default_factory=list)
    source: str
    provenance: str


class ReferenceFleet(BaseModel):
    type: FleetType
    name: str
    display_profile: DisplayProfile | None
    capacity_tons: float
    draft_loaded_cm: float | None = None
    draft_empty_cm: float | None = None
    draft_hull_cm: float | None = None
    vessels_count: int | None = None
    max_seasonal_capacity_tons: float | None = None
    max_daily_flights: int | None = None
    loading_days: float | None = None
    tariff_rub_per_ton: float | None = None
    cost_per_flight_rub: float | None = None
    constraints_ru: list[str] = Field(default_factory=list)
    notes_ru: str | None = None
    provenance: str


class RegionReference(BaseModel):
    region_id: str
    name: str
    short_name: str | None = None
    is_dynamic: bool
    rivers: list[str]
    center: dict[str, float] | None = None
    planned_tons: float | None = None
    delivered_fact_tons: float | None = None
    historical_2026: dict[str, Any] = Field(default_factory=dict)
    navigation_constraints: dict[str, Any] = Field(default_factory=dict)
    carrier: dict[str, Any] = Field(default_factory=dict)
    nodes: list[ReferenceNode]
    segments: list[ReferenceSegment]
    stations: list[ReferenceStation]
    fleet: list[ReferenceFleet]
    capabilities: dict[str, dict[str, Any]]
    data_version: str
    provenance_legend_ru: dict[str, str]


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

class ObservationPoint(BaseModel):
    date: str
    value: float
    source: str
    provenance: str
    quality: Literal["measured", "lower_bound", "model_reanalysis"]
    observed_at: str | None = None
    source_file: str | None = None


class ObservationsResponse(BaseModel):
    region_id: str
    variable: Literal["depth_cm", "water_level_cm", "discharge_m3s"]
    unit: str
    station_id: str | None = None
    segment_id: str | None = None
    purpose: Literal["operational", "evaluation"]
    as_of_date: str | None = None
    date_from: str
    date_to: str
    coverage: Coverage
    reason_ru: str | None = None
    truncated: bool = False
    points: list[ObservationPoint]
    notes_ru: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# ML registry
# ---------------------------------------------------------------------------

class ModelVersionDTO(BaseModel):
    version: str
    status: Literal["active", "candidate", "failed", "archived"]
    trained_at: str | None = None
    registered_at: str
    model_bundle_sha256: str | None = None
    data_sha256: str | None = None
    metrics: dict[str, Any]
    limitations_ru: list[str]
    validation: dict[str, Any] | None = None
    job_id: str | None = None
    source: str


class TrainingCapability(BaseModel):
    available: bool
    reason_ru: str | None = None
    profiles: list[str] = Field(default_factory=list)
    limits: dict[str, Any] = Field(default_factory=dict)


class ModelRegistryResponse(BaseModel):
    items: list[ModelVersionDTO]
    active_version: str | None
    training: TrainingCapability
    inference: TrainingCapability


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

class ForecastInferenceParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    water_drop_cm: int = Field(default=0, ge=0, le=120)
    force_refresh: bool = False


class ForecastInferenceJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["forecast_inference"]
    region_id: str = Field(min_length=1, max_length=64)
    as_of_date: str
    parameters: ForecastInferenceParams = Field(default_factory=ForecastInferenceParams)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class OptimizationParams(RerouteRequest):
    """Те же поля, что RerouteRequest (as_of_date берётся из тела job). early_warning_days для UI = 14."""


class OptimizationJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["optimization"]
    region_id: str = Field(min_length=1, max_length=64)
    as_of_date: str
    parameters: OptimizationParams = Field(default_factory=OptimizationParams)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class TrainingParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: Literal["fast", "full"] = "fast"
    jobs: int = Field(default=2, ge=1, le=8)
    optuna_trials: int = Field(default=0, ge=0, le=30)


class TrainingJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["model_training"]
    parameters: TrainingParams = Field(default_factory=TrainingParams)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ResultRef(BaseModel):
    type: Literal["forecast", "plan", "model_version"]
    id: str
    url: str


class JobDTO(BaseModel):
    job_id: str
    kind: JobKind
    status: JobStatus
    region_id: str | None = None
    as_of_date: str | None = None
    parameters: dict[str, Any]
    requested_at: str
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_ms: float | None = None
    stage: str | None = None
    progress_pct: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    result_ref: ResultRef | None = None
    result: dict[str, Any] | None = None
    model_version: str | None = None
    data_version: str | None = None
    cache_hit: bool = False
    poll_after_ms: int | None = None


class JobListResponse(Page):
    items: list[JobDTO]


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

class AlertHistoryItem(BaseModel):
    from_status: AlertStatus | None
    to_status: AlertStatus
    version: int
    actor: str
    reason: str | None = None
    effective_as_of_date: str | None = None
    decision_ref: str | None = None
    occurred_at: str


class AlertDTO(BaseModel):
    alert_id: str
    type: AlertType
    severity: RiskLevel
    title: str
    description: str
    region_id: str | None = None
    river: str | None = None
    node_id: str | None = None
    segment_id: str | None = None
    lat: float | None = None
    lon: float | None = None
    geo: bool
    detected_at: str
    as_of_date: str | None = None
    first_as_of_date: str | None = None
    last_as_of_date: str | None = None
    active_on_date: bool | None = None
    status: AlertStatus
    version: int
    status_history: list[AlertHistoryItem] = Field(default_factory=list)
    source: str
    forecast_id: str | None = None
    run_id: str | None = None
    recommendation_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    provenance: str


class AlertListResponse(Page):
    items: list[AlertDTO]
    as_of_date: str | None = None


class AlertPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: AlertStatus
    expected_version: int = Field(ge=1)
    reason: str | None = Field(default=None, max_length=500)
    actor: str = Field(default="demo-operator", max_length=120)
    effective_as_of_date: str | None = None
    decision_ref: str | None = Field(default=None, max_length=80)
    evidence_ref: str | None = Field(default=None, max_length=80)
    confirm_resolution: bool = False


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

class AuditEventDTO(BaseModel):
    event_id: str
    event_type: str
    actor: str
    occurred_at: str
    as_of_date: str | None = None
    region_id: str | None = None
    related: dict[str, Any]
    summary_ru: str
    details: dict[str, Any]


class AuditListResponse(Page):
    items: list[AuditEventDTO]


# ---------------------------------------------------------------------------
# Forecasts, plans, comparison, recommendations
# ---------------------------------------------------------------------------

class StoredForecastDTO(BaseModel):
    forecast_id: str
    region_id: str
    issue_date: str
    water_drop_cm: int
    model_version: str | None = None
    data_version: str
    computed_at: str
    job_id: str | None = None
    forecast: dict[str, Any]
    provenance: str = "MODEL"


class StoredPlanDTO(BaseModel):
    plan_id: str
    region_id: str
    as_of_date: str
    horizon_days: int
    objective: Objective | None = None
    source: str
    job_id: str | None = None
    request: dict[str, Any]
    model_version: str | None = None
    data_version: str
    forecast_issue_date: str | None = None
    plan_sha256: str
    created_at: str
    summary: dict[str, Any]
    plan: dict[str, Any]
    provenance: str
    links: dict[str, str]


class TransportLoadItem(BaseModel):
    fleet_type: FleetType
    display_profile: DisplayProfile | None
    capacity_tons: float | None
    tons: float
    voyages_count: int | None
    average_load_pct: float | None
    load_fraction_limit: float | None
    cost_mln_rub: float
    departure_dates: list[str] = Field(default_factory=list)
    arrival_dates: list[str] = Field(default_factory=list)
    action_ids: list[str] = Field(default_factory=list)
    per_voyage: list[dict[str, Any]] | None = None
    provenance: str = "MODEL"


class ComparisonGroup(BaseModel):
    node_id: str
    node_name: str
    river: str
    cargo_category: int
    demand_remaining_tons: float
    before: list[TransportLoadItem]
    after: list[TransportLoadItem]
    before_deferred_tons: float
    after_deferred_tons: float
    before_unmet_tons: float
    after_unmet_tons: float
    mass_balance_ok: bool
    deltas: dict[str, float | None]
    changed: bool
    recommendation_id: str | None = None
    explanation_ru: str


class PlanComparisonDTO(BaseModel):
    baseline_plan_id: str | None
    proposed_plan_id: str
    region_id: str
    as_of_date: str
    status: Literal["available", "comparison_unavailable"]
    comparison_basis: Literal["saved_plan", "computed_status_quo"] | None = None
    basis_description_ru: str | None = None
    reason_ru: str | None = None
    groups: list[ComparisonGroup] = Field(default_factory=list)
    totals: dict[str, Any] = Field(default_factory=dict)
    provenance: str = "MODEL"


class RecommendationDTO(BaseModel):
    recommendation_id: str
    plan_id: str
    baseline_plan_id: str | None
    action_ids: list[str]
    alert_ids: list[str]
    region_id: str
    river: str | None
    node_id: str
    cargo_category: int
    status: RecommendationStatus
    version: int
    as_of_date: str
    description_ru: str
    reasons_ru: list[str]
    comparison_ref: str
    metrics: dict[str, Any]
    part_of_joint_plan: bool
    sibling_recommendation_ids: list[str]
    decisions: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str
    provenance: str


class RecommendationListResponse(Page):
    items: list[RecommendationDTO]


class RecommendationDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["reject", "accept"]
    reason: str | None = Field(default=None, max_length=500)
    actor: str = Field(default="demo-operator", max_length=120)
    expected_version: int = Field(ge=1)
    idempotency_key: str = Field(min_length=1, max_length=128)


class RecommendationDecisionResponse(BaseModel):
    recommendation: RecommendationDTO
    decision_id: str
    idempotent_replay: bool
    next_step_ru: str | None = None
    commit_id: str | None = None
    quote_id: str | None = None
    plan_sha256: str | None = None


# ---------------------------------------------------------------------------
# Snapshot & timeline
# ---------------------------------------------------------------------------

class MetricMeta(BaseModel):
    unit: str
    coverage: Coverage
    source: str | None = None
    denominator: str | None = None
    comparable_to: str | None = None
    as_of_date: str
    reason_ru: str | None = None
    provenance: str


class SnapshotKpis(BaseModel):
    plan_completion_pct: float | None
    cargo_at_risk_tons: float | None
    critical_alerts_count: int | None
    settlements_at_risk_count: int | None
    expected_savings_mln_rub: float | None
    fleet_availability_pct: float | None
    forecast_completion_pct: float | None
    accepted_decisions_count: int | None


class SegmentState(BaseModel):
    segment_id: str
    name_ru: str | None = None
    region_id: str
    river: str
    node_ids: list[str]
    severity: RiskLevel
    p_below_std_draft_max: float | None = None
    depth_p10_min_cm: float | None = None
    worst_date: str | None = None
    lat: float | None = None
    lon: float | None = None
    geojson_feature_id: str | None = None
    issue_date: str | None = None
    source: str | None = None
    alert_ids: list[str] = Field(default_factory=list)


class OpsSnapshot(BaseModel):
    as_of_date: str
    region_id: str | None = None
    river: str | None = None
    coverage: Coverage
    coverage_details: dict[str, FieldCoverage]
    kpis: SnapshotKpis
    metric_metadata: dict[str, MetricMeta]
    series: dict[str, Any]
    by_river: list[dict[str, Any]]
    by_node: list[dict[str, Any]]
    by_category: list[dict[str, Any]]
    transport_breakdown: list[dict[str, Any]]
    fleet: list[dict[str, Any]]
    segment_states: list[SegmentState]
    alert_ids: list[str]
    latest_recommendations: list[dict[str, Any]]
    forecast_refs: list[dict[str, Any]]
    plan_refs: list[dict[str, Any]]
    versions: dict[str, Any]
    provenance: str = "MODEL"


class TimelineDay(BaseModel):
    date: str
    coverage: Coverage
    risk: RiskLevel
    forecast_available: bool
    season_model_available: bool
    forecast_ref: str | None = None
    snapshot_url: str
    active_alerts_count: int
    plans_count: int


class OpsTimeline(BaseModel):
    date_from: str
    date_to: str
    region_id: str | None = None
    river: str | None = None
    days: list[TimelineDay]
    data_bounds: dict[str, Any]
    cost_note_ru: str


# ---------------------------------------------------------------------------
# Logistics
# ---------------------------------------------------------------------------

class LogisticsResponse(BaseModel):
    region_id: str
    as_of_date: str
    river: str | None = None
    plan_id: str | None = None
    coverage: Coverage
    coverage_details: dict[str, FieldCoverage]
    shipments: list[dict[str, Any]]
    simulated_trips: list[dict[str, Any]]
    fleet: list[dict[str, Any]]
    settlements: list[dict[str, Any]]
    warehouses: FieldCoverage
    provenance: str = "MODEL"


# ---------------------------------------------------------------------------
# Compare-2026 timeline
# ---------------------------------------------------------------------------

class CompareTimelineResponse(BaseModel):
    region_id: str
    date_from: str
    date_to: str
    scenario: Literal["status_quo_2026", "baseline_scenario", "both"]
    coverage: Coverage
    reason_ru: str | None = None
    days: list[dict[str, Any]]
    fact: dict[str, Any]
    versions: dict[str, Any]
    provenance: str = "MODEL"
