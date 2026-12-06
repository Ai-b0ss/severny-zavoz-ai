from __future__ import annotations

from datetime import date
import math
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

Provenance = Literal["FACT_2026", "MODEL", "ASSUMPTION"]
MeasureType = Literal[
    "ACCELERATE_RIVER",
    "PARTIAL_LOAD",
    "LIGHTERAGE",
    "REALLOCATE_VESSEL",
    "WINTER_ROAD",
    "AVIATION_LAST_RESORT",
    "UNMET_DEMAND",
    "DEFERRED",
]

WATER_VESSEL_MEASURES: tuple[str, ...] = (
    "ACCELERATE_RIVER",
    "PARTIAL_LOAD",
    "LIGHTERAGE",
    "REALLOCATE_VESSEL",
)


Slo411fzStatus = Literal["PASS", "WARN", "BREACH"]
HitlRiskTier = Literal["green", "red"]
Objective = Literal["max_delivery", "min_cost", "min_risk", "balanced"]

# Новые (Sprint 4B) необязательные поля запроса: при значении по умолчанию не попадают в model_dump,
# чтобы legacy-DTO, хэши и кэш-ключи старых клиентов не менялись.
_SPRINT4_REQUEST_DEFAULTS: dict[str, Any] = {
    "objective": None,
    "max_budget_increase_pct": None,
    "baseline_plan_id": None,
    "allow_aviation": True,
    "allow_partial_load": True,
    "allow_reallocation": True,
}


class RerouteRequest(BaseModel):
    as_of_date: str | None = None
    water_drop_cm: int = Field(default=0, ge=0, le=120)
    early_warning_days: int = Field(default=14, ge=3, le=14)
    storm_disruption: bool = Field(default=True)
    allow_lighterage: bool = Field(default=True)
    allow_winter_road: bool = Field(default=True)
    scenario: Literal["baseline"] = Field(default="baseline")
    excluded_actions: list[str] = Field(default_factory=list)
    node_caps: dict[str, dict[str, float]] = Field(default_factory=dict)
    pareto_mode: bool = Field(default=False)
    wind_speed_ms: float = Field(default=0.0, ge=0.0, le=35.0)
    wind_direction_deg: float = Field(default=180.0, ge=0.0, lt=360.0)
    fuel_shortage_pct: float = Field(default=0.0, ge=0.0, le=80.0)
    vessel_breakdown_count: int = Field(default=0, ge=0, le=20)
    # --- Sprint 4B (необязательные; отсутствие = legacy-поведение) ---
    objective: Objective | None = Field(
        default=None,
        description="Цель оптимизации: max_delivery | min_cost | min_risk | balanced; null = legacy обобщённая стоимость",
    )
    max_budget_increase_pct: float | None = Field(
        default=None,
        ge=0.0,
        le=500.0,
        allow_inf_nan=False,
        description="Допустимый рост транспортных затрат к сопоставимой базе, %; null = без лимита",
    )
    baseline_plan_id: str | None = Field(
        default=None,
        max_length=64,
        description="Сохранённый исходный план — база бюджета и сравнения «До/После»",
    )
    allow_aviation: bool = Field(default=True, description="Разрешить авиамост Ан-26")
    allow_partial_load: bool = Field(default=True, description="Разрешить речные рейсы с недогрузом")
    allow_reallocation: bool = Field(
        default=True,
        description="Переброска судов (REALLOCATE_VESSEL) в LP не моделируется: параметр не влияет на расчёт (capability=false)",
    )

    @property
    def has_sprint4_fields(self) -> bool:
        return any(getattr(self, k) != v for k, v in _SPRINT4_REQUEST_DEFAULTS.items())

    @model_validator(mode="after")
    def _validate_opt_in_overrides(self) -> "RerouteRequest":
        cleaned_excluded: list[str] = []
        for item in self.excluded_actions:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("excluded_actions entries must be non-empty strings")
            cleaned_excluded.append(item.strip())
        self.excluded_actions = cleaned_excluded

        cleaned_caps: dict[str, dict[str, float]] = {}
        for node_id, measures in self.node_caps.items():
            if not isinstance(node_id, str) or not node_id.strip():
                raise ValueError("node_caps node_id keys must be non-empty strings")
            if not isinstance(measures, dict):
                raise ValueError(f"node_caps[{node_id!r}] must be an object mapping measure_type to cap tons")
            node_clean: dict[str, float] = {}
            for mkey, cap_val in measures.items():
                if not isinstance(mkey, str) or not mkey.strip():
                    raise ValueError(f"node_caps[{node_id!r}] measure keys must be non-empty strings")
                if isinstance(cap_val, bool) or not math.isfinite(float(cap_val)) or float(cap_val) < 0.0:
                    raise ValueError(
                        f"node_caps[{node_id!r}][{mkey!r}] must be a finite number >= 0.0"
                    )
                node_clean[mkey.strip()] = float(cap_val)
            cleaned_caps[node_id.strip()] = node_clean
        self.node_caps = cleaned_caps
        return self

    @property
    def has_opt_in_overrides(self) -> bool:
        return bool(
            self.excluded_actions
            or self.node_caps
            or self.pareto_mode
            or self.wind_speed_ms > 0.0
            or self.wind_direction_deg != 180.0
            or self.fuel_shortage_pct > 0.0
            or self.vessel_breakdown_count > 0
        )

    @model_serializer(mode="wrap")
    def _drop_sprint4_defaults(self, handler):  # без аннотации: схема OpenAPI остаётся схемой модели
        # Новые поля Sprint 4B в значениях по умолчанию не сериализуются (HTTP legacy-ответы не меняются).
        data = handler(self)
        if isinstance(data, dict):
            for key, default in _SPRINT4_REQUEST_DEFAULTS.items():
                if key in data and getattr(self, key) == default:
                    data.pop(key, None)
        return data

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        data = super().model_dump(*args, **kwargs)
        if not self.excluded_actions:
            data.pop("excluded_actions", None)
        if not self.node_caps:
            data.pop("node_caps", None)
        if not self.pareto_mode:
            data.pop("pareto_mode", None)
        if self.wind_speed_ms == 0.0:
            data.pop("wind_speed_ms", None)
            if self.wind_direction_deg == 180.0:
                data.pop("wind_direction_deg", None)
        if self.fuel_shortage_pct == 0.0:
            data.pop("fuel_shortage_pct", None)
        if self.vessel_breakdown_count == 0:
            data.pop("vessel_breakdown_count", None)
        for key, default in _SPRINT4_REQUEST_DEFAULTS.items():
            if data.get(key, default) == default:
                data.pop(key, None)
        return data

    @field_validator("as_of_date")
    @classmethod
    def _validate_date(cls, value: str | None) -> str | None:
        if value is not None:
            date.fromisoformat(value)
        return value


class RerouteAction(BaseModel):
    departure_date: str | None = None
    arrival_date: str | None = None
    load_fraction: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    passage_checks: list[dict[str, bool | str | int | float]] = Field(default_factory=list)
    return_passage_checks: list[dict[str, bool | str | int | float]] = Field(default_factory=list)
    node_id: str
    node_name: str
    river: str
    measure_type: MeasureType
    measure_label_ru: str
    cargo_category: Literal[1, 2, 3]
    tons: float = Field(ge=0.0, allow_inf_nan=False)
    cost_mln_rub: float = Field(ge=0.0, allow_inf_nan=False)
    lead_time_days: int = Field(ge=0)
    physical_depth_cm: int = Field(default=0, ge=0)
    required_draft_cm: int = Field(default=0, ge=0)
    under_keel_clearance_cm: int = Field(default=0, ge=0)
    return_depth_cm: int = Field(default=0, ge=0)
    required_empty_draft_cm: int = Field(default=0, ge=0)
    voyages_count: int = Field(default=0, ge=0)
    explanation_ru: str
    provenance: Provenance = "MODEL"

    @model_validator(mode="after")
    def _validate_physical_draft(self) -> "RerouteAction":
        if self.measure_type in WATER_VESSEL_MEASURES:
            if self.required_draft_cm <= 0:
                raise ValueError(
                    f"Water measure {self.measure_type} requires required_draft_cm > 0"
                )
            if self.physical_depth_cm < self.required_draft_cm:
                raise ValueError(
                    f"Physical draft invariant violated on {self.node_id} ({self.measure_type}): "
                    f"physical_depth_cm={self.physical_depth_cm} < "
                    f"required_draft_cm={self.required_draft_cm} "
                    f"(incl. UKC {self.under_keel_clearance_cm} cm)"
                )
            for check in self.passage_checks:
                if check.get("binding") is False:
                    continue
                if float(check.get("depth_cm", check["depth_p05_cm"])) + 1e-6 < float(check["required_cm"]):
                    raise ValueError(f"Недостаточная глубина участка {check['segment_id']} на {check['date']}")
            for check in self.return_passage_checks:
                # Beyond the 14-day horizon a passage is advisory (priced risk, re-checked daily).
                if check.get("binding") is False:
                    continue
                if float(check.get("depth_cm", check["depth_p05_cm"])) + 1e-6 < float(check["required_cm"]):
                    raise ValueError(
                        f"Недостаточная глубина порожнего возврата на участке {check['segment_id']} на {check['date']}"
                    )
            if self.required_empty_draft_cm <= 0:
                raise ValueError(
                    f"Water measure {self.measure_type} requires required_empty_draft_cm > 0"
                )
            if self.return_depth_cm < self.required_empty_draft_cm:
                raise ValueError(
                    f"Empty return draft invariant violated on {self.node_id} ({self.measure_type}): "
                    f"return_depth_cm={self.return_depth_cm} < "
                    f"required_empty_draft_cm={self.required_empty_draft_cm} "
                    f"(incl. UKC {self.under_keel_clearance_cm} cm)"
                )
        return self


class ShadowPriceItem(BaseModel):
    constraint_id: str
    category: Literal[
        "fleet_capacity",
        "expedite_window",
        "dead_gap_411fz",
        "node_cat1_marginal",
        "shoal_draft_bottleneck",
    ]
    node_id: str | None = None
    label_ru: str
    shadow_price_rub_per_unit: float = Field(allow_inf_nan=False)
    unit: str = "₽/т"
    is_binding: bool = False
    slack_value: float = Field(default=0.0, allow_inf_nan=False)
    explanation_ru: str
    provenance: Provenance = "MODEL"


class RejectedMeasure(BaseModel):
    node_id: str
    node_name: str
    measure_type: MeasureType
    reason_code: Literal[
        "LOADED_DRAFT_BLOCKED",
        "EMPTY_RETURN_DRAFT_BLOCKED",
        "STORM_SURGE_BLOCKED",
        "DISABLED_BY_REQUEST",
        "CAPACITY_EXHAUSTED",
    ]
    available_depth_cm: int = Field(default=0, ge=0)
    required_depth_cm: int = Field(default=0, ge=0)
    reason_ru: str
    provenance: Provenance = "MODEL"


class NodeRiskProfile(BaseModel):
    node_id: str
    node_name: str
    normal_depth_cm: int = Field(ge=0)
    depth_p50_cm: int = Field(ge=0)
    depth_p10_cm: int = Field(ge=0)
    depth_p05_cm: int = Field(ge=0)
    depth_p02_cm: int = Field(ge=0)
    storm_surge_cm: int = Field(default=0, ge=0)
    effective_trough_p05_cm: int = Field(ge=0)
    effective_trough_p02_cm: int = Field(ge=0)
    accel_return_depth_cm: int = Field(ge=0)
    lgt_return_depth_cm: int = Field(ge=0)
    std_loaded_req_cm: int = Field(ge=0)
    std_empty_req_cm: int = Field(ge=0)
    lgt_loaded_req_cm: int = Field(ge=0)
    lgt_empty_req_cm: int = Field(ge=0)
    tpc_load_ratio: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    tpc_derated_loaded_draft_cm: int = Field(default=0, ge=0)
    outbound_depth_basis: Literal["p50_with_tpc_derate", "p05_conformal"] = "p05_conformal"
    return_depth_basis: Literal["p05_conformal", "p10_fallback"] = "p05_conformal"
    dead_gap_protected_cat1_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    provenance: Provenance = "MODEL"


class RobustnessSummary(BaseModel):
    tariff_shift_pct: float = Field(default=20.0, allow_inf_nan=False)
    perturbation_mode: Literal["relative_modal_tariffs", "uniform_tariff_scale"] = "relative_modal_tariffs"
    scenarios_tested: int = Field(default=4, ge=0)
    changed_scenarios: list[str] = Field(default_factory=list)
    cost_minus_shift_mln_rub: float = Field(ge=0.0, allow_inf_nan=False)
    cost_base_mln_rub: float = Field(ge=0.0, allow_inf_nan=False)
    cost_plus_shift_mln_rub: float = Field(ge=0.0, allow_inf_nan=False)
    allocation_invariant: bool = True
    status: Literal["ROBUST", "SENSITIVE"] = "ROBUST"
    summary_ru: str = ""
    provenance: Provenance = "MODEL"


class SolverDiagnostics(BaseModel):
    backend: Literal["scipy_highs_milp", "deterministic_fallback"] = "scipy_highs_milp"
    status: Literal["OPTIMAL", "FEASIBLE_FALLBACK", "INFEASIBLE_REFUSAL"] = "OPTIMAL"
    milp_variables_count: int = Field(default=0, ge=0)
    milp_integer_variables_count: int = Field(default=0, ge=0)
    milp_constraints_count: int = Field(default=0, ge=0)
    mip_gap: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    groundings_count: int = Field(default=0, ge=0)
    empty_return_checks_passed: int = Field(default=0, ge=0)
    dead_gap_cat1_protected: bool = True
    mass_balance_error_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    mandate_guard_passed: bool = True
    mandate_guard_breaches: list[str] = Field(default_factory=list)
    mandate_guard_warnings: list[str] = Field(default_factory=list)
    provenance: Provenance = "MODEL"


class CounterfactualImpact(BaseModel):
    id: str
    lever: str
    title_ru: str
    label_ru: str
    counterfactual_label_ru: str
    cost_saving_mln_rub: float = Field(allow_inf_nan=False)
    cost_delta_mln_rub: float = Field(allow_inf_nan=False)
    avia_flights_saved: int
    aviation_flights_delta: int
    avia_tons_saved: float = Field(default=0.0, allow_inf_nan=False)
    unmet_tons_delta: float = Field(default=0.0, allow_inf_nan=False)
    counterfactual_cost_mln_rub: float = Field(ge=0.0, allow_inf_nan=False)
    direction: Literal["saving", "disruption_cost"] = "saving"
    explanation_ru: str
    provenance: Provenance = "MODEL"


class CorporateFleetMetrics(BaseModel):
    carrier_name: str
    demurrage_rate_rub_per_day: int = Field(ge=0)
    # Idle vessel-days avoided vs. the status quo; negative = the plan idles more than the status quo.
    saved_vessel_days: float = Field(allow_inf_nan=False)
    demurrage_saving_mln_rub: float = Field(allow_inf_nan=False)
    fleet_load_factor_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    cost_basis_ru: str = ""
    provenance: Provenance = "MODEL"


class RerouteSummary(BaseModel):
    total_planned_tons: float = Field(ge=0.0, allow_inf_nan=False)
    delivered_tons: float = Field(ge=0.0, allow_inf_nan=False)
    completion_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    unmet_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    deferred_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    unmet_cat2_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cat1_planned_tons: float = Field(ge=0.0, allow_inf_nan=False)
    cat1_delivered_tons: float = Field(ge=0.0, allow_inf_nan=False)
    cat1_deferred_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cat1_completion_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    cat1_timely_pre_freeze_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cat1_timely_pre_freeze_pct: float = Field(default=0.0, ge=0.0, le=100.0, allow_inf_nan=False)
    transport_cost_mln_rub: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    # Sprint 4B: явное разделение. delivered_tons (legacy) включает DEFERRED; committed_tons — нет.
    committed_tons: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Тоннаж под конкретными мерами плана (доставлено до даты + рейсы/зимник/авиа), без DEFERRED и UNMET",
    )
    prior_delivered_tons: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Модельно доставлено до даты решения (статус-кво симуляция, не факт)",
    )
    unmet_penalty_mln_rub: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    risk_penalty_mln_rub: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    total_cost_mln_rub: float = Field(ge=0.0, allow_inf_nan=False)
    accelerated_river_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    reallocated_vessel_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    lighterage_tons: float = Field(ge=0.0, allow_inf_nan=False)
    winter_road_tons: float = Field(ge=0.0, allow_inf_nan=False)
    aviation_tons: float = Field(ge=0.0, allow_inf_nan=False)
    aviation_flights_count: int = Field(ge=0)
    groundings_count: int = Field(default=0, ge=0)
    provenance: Provenance = "MODEL"


class CounterfactualReport(BaseModel):
    region_id: str
    scenario: str
    base_summary: RerouteSummary
    fleet_metrics: CorporateFleetMetrics
    levers: list[CounterfactualImpact] = Field(default_factory=list)
    shadow_prices: list[ShadowPriceItem] = Field(default_factory=list)
    provenance: Provenance = "MODEL"


class ParetoStrategy(BaseModel):
    strategy_id: str
    label_ru: str
    hypothesis_ru: str
    tradeoff_ru: str
    is_dominated: bool = False
    is_recommended_default: bool = False
    slo_411fz_status: Slo411fzStatus = "WARN"
    plan_sha256: str
    delta_cost_mln_rub: float = Field(allow_inf_nan=False)
    delta_cost_pct: float = Field(allow_inf_nan=False)
    delta_aviation_flights: int = 0
    delta_cat1_timely_pre_freeze_pct: float = Field(allow_inf_nan=False)
    delta_unmet_tons: float = Field(default=0.0, allow_inf_nan=False)
    summary: RerouteSummary
    actions: list[RerouteAction] = Field(default_factory=list)
    shadow_price_highlights: list[ShadowPriceItem] = Field(default_factory=list)
    provenance: Provenance = "MODEL"
    # Sprint 4B (portfolio_mode=objectives): цель, сохранённый план и результат цели.
    objective: Objective | None = None
    plan_id: str | None = None
    objective_result: "ObjectiveResult | None" = None

    @model_serializer(mode="wrap")
    def _drop_unset_sprint4(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            for key in ("objective", "plan_id", "objective_result"):
                if data.get(key, 0) is None:
                    data.pop(key, None)
        return data


class BudgetInfo(BaseModel):
    status: Literal["not_requested", "applied", "budget_basis_unavailable"]
    max_budget_increase_pct: float | None = None
    basis: Literal["saved_plan", "computed_legacy_baseline"] | None = None
    basis_plan_id: str | None = None
    base_transport_cost_mln_rub: float | None = None
    limit_transport_cost_mln_rub: float | None = None
    actual_transport_cost_mln_rub: float | None = None
    within_limit: bool | None = None
    binding: bool | None = None
    reason_ru: str | None = None


class ObjectiveResult(BaseModel):
    objective: Objective | None = None
    definition_ru: str
    stages: list[dict[str, Any]] = Field(default_factory=list)
    transport_cost_mln_rub: float = Field(allow_inf_nan=False)
    expected_risk_mln_rub: float = Field(allow_inf_nan=False)
    unmet_penalty_mln_rub: float = Field(allow_inf_nan=False)
    generalized_cost_mln_rub: float = Field(allow_inf_nan=False)
    unmet_tons_by_category: dict[str, float] = Field(default_factory=dict)
    deferred_tons_by_category: dict[str, float] = Field(default_factory=dict)
    late_tons_by_category: dict[str, float] = Field(default_factory=dict)
    normalization: dict[str, Any] | None = None
    budget: BudgetInfo
    capabilities: dict[str, dict[str, Any]] = Field(default_factory=dict)
    ignored_parameters: list[str] = Field(default_factory=list)
    provenance: Provenance = "MODEL"


class ReroutePlan(BaseModel):
    region_id: str
    region_name: str
    scenario: str
    scenario_label_ru: str = ""
    scenario_uplift_provenance: Provenance = "MODEL"
    forecast_coupled: bool = True
    solver_backend: Literal["scipy_highs_milp", "deterministic_fallback"] = "scipy_highs_milp"
    solver_status: Literal["OPTIMAL", "FEASIBLE_FALLBACK", "INFEASIBLE_REFUSAL"] = "OPTIMAL"
    request: RerouteRequest
    summary: RerouteSummary
    fleet_metrics: CorporateFleetMetrics
    counterfactuals: list[CounterfactualImpact] = Field(default_factory=list)
    shadow_prices: list[ShadowPriceItem] = Field(default_factory=list)
    rejected_measures: list[RejectedMeasure] = Field(default_factory=list)
    risk_profile: list[NodeRiskProfile] = Field(default_factory=list)
    robustness: RobustnessSummary | None = None
    explain_basis: str | None = None
    explain_as_of_date: str | None = None
    explain_base_cost_mln_rub: float | None = None
    solver_diagnostics: SolverDiagnostics | None = None
    already_delivered_tons: dict[str, float] = Field(default_factory=dict)
    remaining_demand_tons: dict[str, float] = Field(default_factory=dict)
    actions: list[RerouteAction] = Field(default_factory=list)
    plan_sha256: str | None = Field(default=None)
    pareto_portfolio: list[ParetoStrategy] | None = Field(default=None)
    # Sprint 4B: ссылки на сохранённый неизменяемый план и результат цели (null у legacy-расчёта без хранилища).
    plan_id: str | None = Field(default=None)
    objective_result: ObjectiveResult | None = Field(default=None)
    forecast_issue_date: str | None = Field(default=None)
    recommendation_ids: list[str] | None = Field(default=None)

    @model_serializer(mode="wrap")
    def _drop_unset_sprint4(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            for key in ("plan_id", "objective_result", "forecast_issue_date", "recommendation_ids"):
                if data.get(key, 0) is None:
                    data.pop(key, None)
        return data

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        data = super().model_dump(*args, **kwargs)
        req_data = data.get("request")
        if isinstance(req_data, dict):
            if not self.request.excluded_actions:
                req_data.pop("excluded_actions", None)
            if not self.request.node_caps:
                req_data.pop("node_caps", None)
            if not self.request.pareto_mode:
                req_data.pop("pareto_mode", None)
            if self.request.wind_speed_ms == 0.0:
                req_data.pop("wind_speed_ms", None)
                if self.request.wind_direction_deg == 180.0:
                    req_data.pop("wind_direction_deg", None)
            if self.request.fuel_shortage_pct == 0.0:
                req_data.pop("fuel_shortage_pct", None)
            if self.request.vessel_breakdown_count == 0:
                req_data.pop("vessel_breakdown_count", None)
        if self.plan_sha256 is None:
            data.pop("plan_sha256", None)
        if self.pareto_portfolio is None:
            data.pop("pareto_portfolio", None)
        for key in ("plan_id", "objective_result", "forecast_issue_date", "recommendation_ids"):
            if getattr(self, key) is None:
                data.pop(key, None)
        if isinstance(req_data, dict):
            for key, default in _SPRINT4_REQUEST_DEFAULTS.items():
                if req_data.get(key, default) == default:
                    req_data.pop(key, None)
        return data


def to_dict(model: BaseModel) -> dict:
    return model.model_dump()


ParetoStrategy.model_rebuild()
