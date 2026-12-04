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
    node_id: str; node_name: str; river: str; measure_type: MeasureType; measure_label_ru: str
    cargo_category: Literal[1, 2]; tons: float; cost_mln_rub: float; lead_time_days: int
    explanation_ru: str; provenance: Provenance = "MODEL"

class RerouteSummary(BaseModel):
    total_planned_tons: float; delivered_tons: float; completion_pct: float
    cat1_planned_tons: float; cat1_delivered_tons: float; cat1_completion_pct: float
    total_cost_mln_rub: float; lighterage_tons: float; winter_road_tons: float
    aviation_tons: float; aviation_flights_count: int; provenance: Provenance = "MODEL"

class ReroutePlan(BaseModel):
    region_id: str; region_name: str; scenario: str; request: RerouteRequest
    summary: RerouteSummary; actions: list[RerouteAction]

def to_dict(model: BaseModel) -> dict:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()
