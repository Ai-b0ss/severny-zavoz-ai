/**
 * Ops HQ server API (Sprint 4B backend, PostgreSQL storage): snapshot, alerts with lifecycle,
 * unified audit journal, model registry, background jobs and plan recommendations.
 * Contract: docs/api/OPS_HQ_V8_HANDOFF.md, CONTRACT.md §6.
 *
 * Without OPS_DATABASE_URL the storage endpoints answer 503 storage_unavailable: the app then keeps
 * its offline behaviour (alerts derived from the forecast, a local journal).
 */

import type { RerouteAction } from "./client";

export class OpsApiError extends Error {
  status: number;
  code: string | null;
  constructor(status: number, message: string, code: string | null) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let message = `Ошибка сервера (${r.status})`;
    let code: string | null = null;
    try {
      const body = (await r.json()) as { detail?: unknown; error_code?: string };
      if (typeof body.detail === "string") message = body.detail;
      code = body.error_code ?? null;
    } catch {
      /* not JSON */
    }
    throw new OpsApiError(r.status, message, code);
  }
  return r.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const qs = (params: Record<string, string | number | boolean | null | undefined>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== null && v !== undefined && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
};

/* ------------------------------------------------------------------ DTO */

export type ServerRiskLevel = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL" | "UNKNOWN";
export type ServerAlertStatus = "detected" | "reviewed" | "decision_made" | "resolved";

export interface Page<T> {
  items: T[];
  next_cursor: string | null;
  limit: number;
}

export interface ServerAlert {
  alert_id: string;
  type: "forecast" | "logistics" | "technical";
  severity: ServerRiskLevel;
  title: string;
  description: string;
  region_id: string;
  river: string | null;
  node_id: string | null;
  segment_id: string | null;
  lat: number | null;
  lon: number | null;
  geo: boolean;
  detected_at: string;
  first_as_of_date: string | null;
  last_as_of_date: string | null;
  active_on_date: boolean;
  status: ServerAlertStatus;
  version: number;
  status_history: Array<{ status: ServerAlertStatus; at?: string; reason?: string | null; actor?: string }>;
  source: string;
  recommendation_ids: string[];
}

export interface SnapshotKpis {
  plan_completion_pct: number | null;
  cargo_at_risk_tons: number | null;
  critical_alerts_count: number | null;
  settlements_at_risk_count: number | null;
  expected_savings_mln_rub: number | null;
  fleet_availability_pct: number | null;
  forecast_completion_pct: number | null;
  accepted_decisions_count: number | null;
}

export interface OpsSnapshot {
  as_of_date: string;
  region_id: string | null;
  river: string | null;
  kpis: SnapshotKpis;
  metric_metadata: Record<string, { unit: string; coverage: string; reason_ru: string | null }>;
  alert_ids: string[];
  versions: { model_version: string | null };
}

export interface AuditEvent {
  event_id: string;
  event_type: string;
  actor: string;
  occurred_at: string;
  as_of_date: string | null;
  region_id: string | null;
  related: Record<string, unknown>;
  summary_ru: string;
}

export interface ModelVersion {
  version: string;
  status: "active" | "candidate" | "failed" | "archived";
  trained_at: string | null;
  registered_at: string | null;
  model_bundle_sha256: string | null;
  metrics: Record<string, unknown> | null;
  limitations_ru: string[] | null;
}

export interface ModelRegistry {
  items: ModelVersion[];
  active_version: string | null;
  training: { available: boolean; reason_ru: string | null };
  inference: { available: boolean; reason_ru: string | null };
}

export type JobKind = "forecast_inference" | "optimization" | "model_training";
export type JobStatus = "queued" | "running" | "succeeded" | "failed";

export interface JobDTO {
  job_id: string;
  kind: JobKind;
  status: JobStatus;
  region_id: string | null;
  as_of_date: string | null;
  requested_at: string;
  finished_at: string | null;
  elapsed_ms: number | null;
  stage: string | null;
  progress_pct: number | null;
  error_code: string | null;
  error_message: string | null;
  result_ref: { type: string; id: string; url?: string } | null;
  result: Record<string, unknown> | null;
  poll_after_ms: number | null;
}

export type Objective = "max_delivery" | "min_cost" | "min_risk" | "balanced";

export interface Recommendation {
  recommendation_id: string;
  plan_id: string;
  region_id: string;
  river: string | null;
  node_id: string | null;
  cargo_category: number | null;
  status: "proposed" | "accepted" | "rejected";
  version: number;
  as_of_date: string;
  description_ru: string;
  reasons_ru: string[];
  part_of_joint_plan: boolean;
}

export interface ComparisonTotals {
  transport_cost_mln_rub: number | null;
  unmet_tons: number | null;
  deferred_tons: number | null;
  completion_pct: number | null;
  aviation_tons: number | null;
  aviation_flights_count: number | null;
  cat1_timely_pre_freeze_pct: number | null;
}

export interface PlanComparison {
  baseline_plan_id?: string | null;
  status: "available" | "comparison_unavailable";
  reason_ru: string | null;
  comparison_basis?: "saved_plan" | "computed_status_quo" | null;
  basis_description_ru: string | null;
  totals: { before: ComparisonTotals; after: ComparisonTotals; delta: Partial<ComparisonTotals> } | null;
}

/** A plan the HQ server stored: its actions are the same shape as the solver's. */
export interface StoredPlan {
  plan_id: string;
  objective: string | null;
  plan: { actions: RerouteAction[] };
}

/* ------------------------------------------------------------------ calls */

export const opsApi = {
  snapshot: (asOf: string, regionId?: string | null, river?: string | null) =>
    call<OpsSnapshot>(`/api/ops/snapshot${qs({ as_of_date: asOf, region_id: regionId, river })}`),
  alerts: (asOf: string) => call<Page<ServerAlert>>(`/api/alerts${qs({ as_of_date: asOf, limit: 200 })}`),
  patchAlert: (
    id: string,
    body: { status: ServerAlertStatus; expected_version: number; reason?: string; decision_ref?: string; confirm_resolution?: boolean; effective_as_of_date?: string }
  ) => call<ServerAlert>(`/api/alerts/${encodeURIComponent(id)}`, json("PATCH", body)),
  audit: (limit = 200) => call<Page<AuditEvent>>(`/api/ops/audit${qs({ limit })}`),
  models: () => call<ModelRegistry>("/api/ml/models"),
  startJob: (body: { kind: JobKind; region_id?: string; as_of_date?: string; parameters?: Record<string, unknown>; idempotency_key?: string }, signal?: AbortSignal) =>
    call<JobDTO>("/api/jobs", { ...json("POST", body), signal }),
  job: (id: string, signal?: AbortSignal) => call<JobDTO>(`/api/jobs/${encodeURIComponent(id)}`, { signal }),
  recommendations: (planId: string) => call<Page<Recommendation>>(`/api/recommendations${qs({ plan_id: planId, limit: 200 })}`),
  decide: (id: string, body: { decision: "accept" | "reject"; reason?: string; expected_version: number; idempotency_key: string }) =>
    call<{ recommendation: Recommendation; decision_id: string; next_step_ru: string | null }>(
      `/api/recommendations/${encodeURIComponent(id)}/decision`,
      json("POST", body)
    ),
  plan: (planId: string) => call<StoredPlan>(`/api/ops/plans/${encodeURIComponent(planId)}`),
  comparison: (planId: string) => call<PlanComparison>(`/api/ops/plans/${encodeURIComponent(planId)}/comparison`),
};

/** Starts a job and polls it at the pace the server asks for until it finishes. */
export async function runJob(body: Parameters<typeof opsApi.startJob>[0], onUpdate?: (j: JobDTO) => void, signal?: AbortSignal): Promise<JobDTO> {
  let job = await opsApi.startJob(body, signal);
  onUpdate?.(job);
  while (job.status === "queued" || job.status === "running") {
    const delay = Math.max(400, job.poll_after_ms ?? 1000);
    await new Promise<void>((resolve, reject) => {
      const stop = () => {
        clearTimeout(timer);
        reject(new DOMException("Ожидание остановлено", "AbortError"));
      };
      const timer = setTimeout(() => {
        signal?.removeEventListener("abort", stop);
        resolve();
      }, delay);
      if (signal?.aborted) stop();
      else signal?.addEventListener("abort", stop, { once: true });
    });
    job = await opsApi.job(job.job_id, signal);
    onUpdate?.(job);
  }
  if (job.status === "failed") throw new OpsApiError(500, job.error_message ?? "Задача завершилась ошибкой", job.error_code);
  return job;
}

export const idempotencyKey = (prefix: string) =>
  `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
