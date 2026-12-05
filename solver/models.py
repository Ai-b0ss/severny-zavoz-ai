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
    load_fraction: float = Field(default=1.0, ge=0.0, le=1.0)
    passage_checks: list[dict[str, str | int | float]] = Field(default_factory=list)
    node_id: str
    node_name: str
    river: str
    measure_type: MeasureType
    measure_label_ru: str
    cargo_category: Literal[1, 2, 3]
    tons: float = Field(ge=0.0)
    cost_mln_rub: float = Field(ge=0.0)
    lead_time_days: int = Field(ge=0)
    physical_depth_cm: int = Field(default=0, ge=0)
    required_draft_cm: int = Field(default=0, ge=0)
    under_keel_clearance_cm: int = Field(default=0, ge=0)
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
        return self


class CounterfactualImpact(BaseModel):
    id: str
    lever: str
    title_ru: str
    label_ru: str
    counterfactual_label_ru: str
    cost_saving_mln_rub: float
    cost_delta_mln_rub: float
    avia_flights_saved: int
    aviation_flights_delta: int
    avia_tons_saved: float = 0.0
    unmet_tons_delta: float = 0.0
    counterfactual_cost_mln_rub: float = Field(ge=0.0)
    direction: Literal["saving", "disruption_cost"] = "saving"
    explanation_ru: str
    provenance: Provenance = "MODEL"


class CorporateFleetMetrics(BaseModel):
    carrier_name: str
    demurrage_rate_rub_per_day: int = Field(ge=0)
    saved_vessel_days: float = Field(ge=0.0)
    demurrage_saving_mln_rub: float = Field(ge=0.0)
    fleet_load_factor_pct: float = Field(ge=0.0, le=100.0)
    cost_basis_ru: str = ""
    provenance: Provenance = "MODEL"


class RerouteSummary(BaseModel):
    total_planned_tons: float = Field(ge=0.0)
    delivered_tons: float = Field(ge=0.0)
    completion_pct: float = Field(ge=0.0, le=100.0)
    unmet_tons: float = Field(default=0.0, ge=0.0)
    unmet_cat2_tons: float = Field(default=0.0, ge=0.0)
    cat1_planned_tons: float = Field(ge=0.0)
    cat1_delivered_tons: float = Field(ge=0.0)
    cat1_completion_pct: float = Field(ge=0.0, le=100.0)
    cat1_timely_pre_freeze_tons: float = Field(default=0.0, ge=0.0)
    cat1_timely_pre_freeze_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    transport_cost_mln_rub: float = Field(default=0.0, ge=0.0)
    unmet_penalty_mln_rub: float = Field(default=0.0, ge=0.0)
    risk_penalty_mln_rub: float = Field(default=0.0, ge=0.0)
    total_cost_mln_rub: float = Field(ge=0.0)
    accelerated_river_tons: float = Field(default=0.0, ge=0.0)
    lighterage_tons: float = Field(ge=0.0)
    winter_road_tons: float = Field(ge=0.0)
    aviation_tons: float = Field(ge=0.0)
    aviation_flights_count: int = Field(ge=0)
    provenance: Provenance = "MODEL"


class CounterfactualReport(BaseModel):
    region_id: str
    scenario: str
    base_summary: RerouteSummary
    fleet_metrics: CorporateFleetMetrics
    levers: list[CounterfactualImpact] = Field(default_factory=list)
    provenance: Provenance = "MODEL"


class ReroutePlan(BaseModel):
    region_id: str
    region_name: str
    scenario: str
    forecast_coupled: bool = True
    request: RerouteRequest
    summary: RerouteSummary
    fleet_metrics: CorporateFleetMetrics
    counterfactuals: list[CounterfactualImpact] = Field(default_factory=list)
    actions: list[RerouteAction] = Field(default_factory=list)


def to_dict(model: BaseModel) -> dict:
    return model.model_dump()
