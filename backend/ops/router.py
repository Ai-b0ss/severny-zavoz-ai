"""HTTP-контракт Оперативного штаба и Геоинформационного центра (Sprint 4B): ``/api/ops/*``.

Ошибки: ``{"detail": "<русский текст>", "error_code": "<machine code>"}``; 404/409/422/503.
Хранилище — PostgreSQL (``OPS_DATABASE_URL``); без него доменные эндпоинты отвечают 503 storage_unavailable.
Оператор демо не аутентифицирован (actor — свободная строка, помечается в аудите).
"""
from __future__ import annotations

from typing import Annotated, Any, Callable, Literal, Union

from fastapi import APIRouter, Body, Query
from fastapi.responses import JSONResponse
from pydantic import Field

from backend.ops import alerts as alerts_svc
from backend.ops import jobs as jobs_svc
from backend.ops import planning, views
from backend.ops.common import (
    OpsError,
    clamp_limit,
    decode_cursor_fields,
    encode_cursor,
    iso_date,
    iso_utc,
    parse_2026_date,
    parse_date,
)
from backend.ops.db import transaction
from backend.ops.refdata import build_observations, build_reference
from backend.ops.schemas import (
    AlertDTO,
    AlertListResponse,
    AlertPatchRequest,
    AuditListResponse,
    CompareTimelineResponse,
    ForecastInferenceJobRequest,
    JobDTO,
    JobListResponse,
    LogisticsResponse,
    ModelRegistryResponse,
    ModelVersionDTO,
    ObservationsResponse,
    OpsErrorResponse,
    OpsSnapshot,
    OpsTimeline,
    OptimizationJobRequest,
    PlanComparisonDTO,
    RecommendationDecisionRequest,
    RecommendationDecisionResponse,
    RecommendationDTO,
    RecommendationListResponse,
    RegionReference,
    StoredForecastDTO,
    StoredPlanDTO,
    TrainingJobRequest,
)
from backend.ops.store import audit_row_to_dto, get_forecast

ERRORS: dict[int | str, dict[str, Any]] = {
    404: {"model": OpsErrorResponse, "description": "Объект не найден"},
    409: {"model": OpsErrorResponse, "description": "Конфликт версии/идемпотентности/состояния"},
    422: {"model": OpsErrorResponse, "description": "Некорректные параметры"},
    503: {"model": OpsErrorResponse, "description": "Хранилище или модель недоступны"},
}

JobRequest = Annotated[
    Union[ForecastInferenceJobRequest, OptimizationJobRequest, TrainingJobRequest],
    Field(discriminator="kind"),
]


def build_router(
    get_region: Callable[[str], dict[str, Any]],
    list_regions: Callable[[], list[dict[str, Any]]],
    load_scrubber: Callable[[], dict[str, Any] | None],
) -> APIRouter:
    r = APIRouter(prefix="/api", tags=["ops"], responses=ERRORS)

    def _scope_regions(region_id: str | None) -> list[dict[str, Any]]:
        if region_id:
            return [get_region(region_id)]
        return [x for x in list_regions() if not x.get("is_dynamic")]

    # ---- Reference & observations -------------------------------------------------
    @r.get("/regions/{region_id}/reference", response_model=RegionReference)
    def get_reference(region_id: str) -> dict[str, Any]:
        """Справочник региона: узлы, участки (с координатами), посты/станции, флот с display_profile, возможности LP."""
        return build_reference(get_region(region_id))

    @r.get("/regions/{region_id}/observations", response_model=ObservationsResponse)
    def get_observations(
        region_id: str,
        variable: Literal["depth_cm", "water_level_cm", "discharge_m3s"],
        station_id: str | None = None,
        segment_id: str | None = None,
        date_from: Annotated[str | None, Query(alias="from")] = None,
        date_to: Annotated[str | None, Query(alias="to")] = None,
        as_of_date: str | None = None,
        purpose: Literal["operational", "evaluation"] = "operational",
    ) -> dict[str, Any]:
        """Наблюдения (факт/реанализ). В operational-режиме — только до as_of_date (без утечки будущего)."""
        return build_observations(get_region(region_id), variable=variable, station_id=station_id, segment_id=segment_id,
                                  date_from=date_from, date_to=date_to, as_of_date=as_of_date, purpose=purpose)

    # ---- Snapshot / timeline / logistics -------------------------------------------
    @r.get("/ops/snapshot", response_model=OpsSnapshot)
    def get_snapshot(as_of_date: str, region_id: str | None = None, river: str | None = None,
                     node_id: str | None = None) -> dict[str, Any]:
        """Состояние штаба на дату (KPI с метаданными, ряды ≤ даты, участки, алерты, рекомендации). Без ML/LP."""
        return views.build_snapshot(_scope_regions(region_id), as_of_date, region_id=region_id, river=river,
                                    node_id=node_id, scrubber=load_scrubber())

    @r.get("/ops/timeline", response_model=OpsTimeline)
    def get_timeline(date_from: Annotated[str | None, Query(alias="from")] = None,
                     date_to: Annotated[str | None, Query(alias="to")] = None, region_id: str | None = None,
                     river: str | None = None) -> dict[str, Any]:
        """365 дней 2026 г.: покрытие, риск, ссылки на snapshot. Читает только предрасчёт и БД."""
        return views.build_timeline(_scope_regions(region_id), date_from=date_from, date_to=date_to,
                                    region_id=region_id, river=river, scrubber=load_scrubber())

    @r.get("/regions/{region_id}/logistics", response_model=LogisticsResponse)
    def get_logistics(region_id: str, as_of_date: str, river: str | None = None, plan_id: str | None = None) -> dict[str, Any]:
        """Отгрузки плана (action_id), модельные рейсы ML v3 на дату, флот, поселения. Склады — no_data."""
        return views.build_logistics(get_region(region_id), as_of_date=as_of_date, river=river, plan_id=plan_id)

    @r.get("/regions/{region_id}/compare-2026/timeline", response_model=CompareTimelineResponse)
    def get_compare_timeline(region_id: str, date_from: Annotated[str | None, Query(alias="from")] = None,
                             date_to: Annotated[str | None, Query(alias="to")] = None,
                             scenario: Literal["status_quo_2026", "baseline_scenario", "both"] = "both") -> dict[str, Any]:
        """Дневная ретроспектива 2026: status quo vs ML v3 сценарий (модель) + итоговый факт."""
        return views.build_compare_timeline(get_region(region_id), date_from=date_from, date_to=date_to, scenario=scenario)

    # ---- Alerts ---------------------------------------------------------------------
    @r.get("/alerts", response_model=AlertListResponse)
    def get_alerts(
        as_of_date: str | None = None,
        region_id: str | None = None,
        river: str | None = None,
        severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL", "UNKNOWN"] | None = None,
        status: Literal["detected", "reviewed", "decision_made", "resolved"] | None = None,
        type: Literal["forecast", "logistics", "technical"] | None = None,  # noqa: A002
        active_only: bool = False,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Реестр алертов; статус/тяжесть/активность — на as_of_date. Пагинация items/next_cursor/limit."""
        region = get_region(region_id) if region_id else None
        return alerts_svc.list_alerts(as_of_date=as_of_date, region_id=region_id, region=region, river=river,
                                      severity=severity, status=status, alert_type=type, active_only=active_only,
                                      cursor=cursor, limit=limit)

    @r.get("/alerts/{alert_id}", response_model=AlertDTO)
    def get_alert(alert_id: str, as_of_date: str | None = None) -> dict[str, Any]:
        return alerts_svc.get_alert(alert_id, as_of_date)

    @r.patch("/alerts/{alert_id}", response_model=AlertDTO)
    def patch_alert(alert_id: str, body: AlertPatchRequest) -> dict[str, Any]:
        """Жизненный цикл detected → reviewed → decision_made → resolved (expected_version; 409 при конфликте)."""
        return alerts_svc.patch_alert(alert_id, body)

    # ---- Jobs -----------------------------------------------------------------------
    @r.post("/jobs", response_model=JobDTO, status_code=202,
            responses={200: {"model": JobDTO, "description": "Повтор idempotency_key с тем же телом: прежний job"}})
    def post_job(body: Annotated[JobRequest, Body()]) -> JSONResponse:
        """Постановка вычисления (202). Повтор с тем же idempotency_key и телом возвращает прежний job (200)."""
        if isinstance(body, TrainingJobRequest):
            job, created = jobs_svc.submit_job("model_training", region_id=None, as_of_date=None,
                                               parameters=body.parameters.model_dump(), idempotency_key=body.idempotency_key)
        else:
            params = body.parameters.model_dump(mode="json")
            params.pop("as_of_date", None)
            if isinstance(body, OptimizationJobRequest):
                params = {k: v for k, v in params.items() if v is not None or k in ("objective",)}
            job, created = jobs_svc.submit_job(body.kind, region_id=body.region_id, as_of_date=body.as_of_date,
                                               parameters=params, idempotency_key=body.idempotency_key)
        return JSONResponse(status_code=202 if created else 200, content=JobDTO.model_validate(job).model_dump(mode="json"),
                            headers={"Location": f"/api/jobs/{job['job_id']}"})

    @r.get("/jobs", response_model=JobListResponse)
    def get_jobs(kind: Literal["forecast_inference", "optimization", "model_training"] | None = None,
                 status: Literal["queued", "running", "succeeded", "failed"] | None = None,
                 region_id: str | None = None, cursor: str | None = None, limit: int | None = None) -> dict[str, Any]:
        return jobs_svc.list_jobs(kind=kind, status=status, region_id=region_id, cursor=cursor, limit=limit)

    @r.get("/jobs/{job_id}", response_model=JobDTO)
    def get_job(job_id: str) -> dict[str, Any]:
        return jobs_svc.get_job(job_id)

    @r.get("/ml/models", response_model=ModelRegistryResponse)
    def get_models() -> dict[str, Any]:
        """Реестр версий ML (активная/кандидаты/архив) и доступность обучения/инференса."""
        return jobs_svc.model_registry()

    @r.get("/ml/models/{version}", response_model=ModelVersionDTO)
    def get_model(version: str) -> dict[str, Any]:
        """Сведения и метрики версии модели (split/горизонт/источник — в metrics)."""
        return jobs_svc.get_model_version(version)

    @r.get("/ops/forecasts/{forecast_id}", response_model=StoredForecastDTO)
    def get_forecast_by_id(forecast_id: str) -> dict[str, Any]:
        """Неизменяемый прогноз, сохранённый job forecast_inference."""
        row = get_forecast(forecast_id)
        if row is None:
            raise OpsError(404, "forecast_not_found", f"Прогноз '{forecast_id[:64]}' не найден")
        return {"forecast_id": row["forecast_id"], "region_id": row["region_id"], "issue_date": iso_date(row["issue_date"]),
                "water_drop_cm": row["water_drop_cm"], "model_version": row["model_version"],
                "data_version": row["data_version"], "computed_at": iso_utc(row["computed_at"]), "job_id": row["job_id"],
                "forecast": row["payload"], "provenance": "MODEL"}

    # ---- Plans & recommendations ----------------------------------------------------
    @r.get("/ops/plans/{plan_id}", response_model=StoredPlanDTO)
    def get_plan(plan_id: str) -> dict[str, Any]:
        return planning.get_plan(plan_id)

    @r.get("/ops/plans/{plan_id}/comparison", response_model=PlanComparisonDTO)
    def get_plan_comparison(plan_id: str, baseline_plan_id: str | None = None) -> dict[str, Any]:
        """«До/После» по узлам × категориям: тоннаж, рейсы, средняя загрузка, отложено (не доставлено), недовоз.

        Без baseline_plan_id — «До» из расчёта (status quo той же даты или baseline_plan_id запроса плана)."""
        return planning.get_comparison(plan_id, None, get_region, baseline_plan_id=baseline_plan_id)

    @r.get("/recommendations", response_model=RecommendationListResponse)
    def get_recommendations(as_of_date: str | None = None, region_id: str | None = None, river: str | None = None,
                            node_id: str | None = None,
                            status: Literal["proposed", "accepted", "rejected"] | None = None,
                            plan_id: str | None = None, cursor: str | None = None, limit: int | None = None) -> dict[str, Any]:
        region = get_region(region_id) if region_id else None
        return planning.list_recommendations(region=region, as_of_date=as_of_date, river=river, node_id=node_id,
                                             status=status, plan_id=plan_id, cursor=cursor, limit=limit)

    @r.get("/recommendations/{recommendation_id}", response_model=RecommendationDTO)
    def get_recommendation(recommendation_id: str) -> dict[str, Any]:
        return planning.get_recommendation(recommendation_id)

    @r.post("/recommendations/{recommendation_id}/decision", response_model=RecommendationDecisionResponse)
    def post_recommendation_decision(recommendation_id: str, body: RecommendationDecisionRequest) -> dict[str, Any]:
        """reject — идемпотентно; accept — весь совместный план через LATCH (котировка + коммит, Shadow Mode)."""
        return planning.decide_recommendation(recommendation_id, body, get_region)

    # ---- Audit ----------------------------------------------------------------------
    @r.get("/ops/audit", response_model=AuditListResponse)
    def get_audit(region_id: str | None = None, event_type: str | None = None, as_of_date: str | None = None,
                  date_from: Annotated[str | None, Query(alias="from")] = None,
                  date_to: Annotated[str | None, Query(alias="to")] = None,
                  related_id: str | None = None, cursor: str | None = None, limit: int | None = None) -> dict[str, Any]:
        """Журнал аудита (новые сверху). from/to — даты UTC события (occurred_at, включительно);
        as_of_date — дата симуляции события ≤ даты (события без даты симуляции включаются)."""
        lim = clamp_limit(limit)
        as_of = parse_2026_date(as_of_date, "as_of_date")
        d_from = parse_date(date_from, "from")
        d_to = parse_date(date_to, "to")
        if d_from is not None and d_to is not None and d_to < d_from:
            raise OpsError(422, "invalid_date_range", "to раньше from")
        where, params = ["TRUE"], []
        if d_from is not None:
            where.append("occurred_at >= %s::date")
            params.append(d_from)
        if d_to is not None:
            where.append("occurred_at < (%s::date + 1)")
            params.append(d_to)
        if region_id:
            where.append("region_id=%s")
            params.append(region_id)
        if event_type:
            where.append("event_type=%s")
            params.append(event_type)
        if as_of is not None:
            where.append("(as_of_date IS NULL OR as_of_date <= %s)")
            params.append(as_of)
        if related_id:
            where.append("EXISTS (SELECT 1 FROM jsonb_each_text(related) j WHERE j.value = %s)")
            params.append(related_id)
        cur = decode_cursor_fields(cursor, ("t", "id"), datetime_keys=("t",))
        if cur:
            where.append("(occurred_at, event_id) < (%s::timestamptz, %s)")
            params += [cur["t"], cur["id"]]
        with transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM audit_events WHERE {' AND '.join(where)} ORDER BY occurred_at DESC, event_id DESC LIMIT %s",
                [*params, lim + 1],
            ).fetchall()
        nxt = None
        if len(rows) > lim:
            last = rows[lim - 1]
            nxt = encode_cursor({"t": iso_utc(last["occurred_at"]), "id": last["event_id"]})
        return {"items": [audit_row_to_dto(x) for x in rows[:lim]], "next_cursor": nxt, "limit": lim}

    return r


__all__ = ["build_router"]
