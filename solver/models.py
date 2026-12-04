from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field

Provenance = Literal["FACT_2026", "MODEL", "ASSUMPTION"]
MeasureType = Literal["ACCELERATE_RIVER", "LIGHTERAGE", "REALLOCATE_VESSEL", "WINTER_ROAD", "AVIATION_LAST_RESORT"]


class RerouteRequest(BaseModel):
    water_drop_cm: int = Field(default=0, ge=0, le=120)
    early_warning_days: int = Field(default=14, ge=3, le=35)
    storm_disruption: bool = Field(default=True)
    allow_lighterage: bool = Field(default=True)
    allow_winter_road: bool = Field(default=True)
    scenario: Literal["baseline", "optimistic"] = Field(default="baseline")


class RerouteAction(BaseModel):
    node_id: str
    node_name: str
    river: str
    measure_type: MeasureType
    measure_label_ru: str
    cargo_category: Literal[1, 2]
    tons: float
    cost_mln_rub: float
    lead_time_days: int
    physical_depth_cm: int = 0
    required_draft_cm: int = 0
    explanation_ru: str
    provenance: Provenance = "MODEL"


class CounterfactualImpact(BaseModel):
    lever: str
    label_ru: str
    cost_delta_mln_rub: float
    aviation_flights_delta: int
    explanation_ru: str


class CorporateFleetMetrics(BaseModel):
    carrier_name: str
    demurrage_rate_rub_per_day: int
    saved_vessel_days: float
    demurrage_saving_mln_rub: float
    fleet_load_factor_pct: float
    provenance: Provenance = "MODEL"


class RerouteSummary(BaseModel):
    total_planned_tons: float
    delivered_tons: float
    completion_pct: float
    cat1_planned_tons: float
    cat1_delivered_tons: float
    cat1_completion_pct: float
    cat1_timely_pre_freeze_tons: float = 0.0
    cat1_timely_pre_freeze_pct: float = 0.0
    total_cost_mln_rub: float
    lighterage_tons: float
    winter_road_tons: float
    aviation_tons: float
    aviation_flights_count: int
    provenance: Provenance = "MODEL"


class ReroutePlan(BaseModel):
    region_id: str
    region_name: str
    scenario: str
    forecast_coupled: bool = True
    request: RerouteRequest
    summary: RerouteSummary
    fleet_metrics: CorporateFleetMetrics
    counterfactuals: list[CounterfactualImpact] = []
    actions: list[RerouteAction]


def to_dict(model: BaseModel) -> dict:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()
