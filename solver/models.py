from __future__ import annotations

from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

Provenance = Literal["FACT_2026", "MODEL", "ASSUMPTION"]
MeasureType = Literal[
    "ACCELERATE_RIVER",
    "PARTIAL_LOAD",
    "LIGHTERAGE",
    "REALLOCATE_VESSEL",
    "WINTER_ROAD",
    "AVIATION_LAST_RESORT",
    "UNMET_DEMAND",
]

WATER_VESSEL_MEASURES: tuple[str, ...] = (
    "ACCELERATE_RIVER",
    "PARTIAL_LOAD",
    "LIGHTERAGE",
    "REALLOCATE_VESSEL",
)


class RerouteRequest(BaseModel):
    as_of_date: str | None = None
    water_drop_cm: int = Field(default=0, ge=0, le=120)
    early_warning_days: int = Field(default=14, ge=3, le=35)
    storm_disruption: bool = Field(default=True)
    allow_lighterage: bool = Field(default=True)
    allow_winter_road: bool = Field(default=True)
    scenario: Literal["baseline", "optimistic"] = Field(default="baseline")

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
                if float(check["depth_p05_cm"]) + 1e-6 < float(check["required_cm"]):
                    raise ValueError(f"Недостаточная глубина участка {check['segment_id']} на {check['date']}")
            for check in self.return_passage_checks:
                # Beyond the 14-day daily horizon the empty return is advisory (priced risk, re-checked daily).
                if check.get("binding") is False:
                    continue
                if float(check["depth_p05_cm"]) + 1e-6 < float(check["required_cm"]):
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
    unmet_cat2_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cat1_planned_tons: float = Field(ge=0.0, allow_inf_nan=False)
    cat1_delivered_tons: float = Field(ge=0.0, allow_inf_nan=False)
    cat1_completion_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    cat1_timely_pre_freeze_tons: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cat1_timely_pre_freeze_pct: float = Field(default=0.0, ge=0.0, le=100.0, allow_inf_nan=False)
    transport_cost_mln_rub: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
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


def to_dict(model: BaseModel) -> dict:
    return model.model_dump()
