export type Provenance = "FACT_2026" | "MODEL" | "ASSUMPTION";
export type RiskLevel = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
export type SeasonFilter = "all" | "navigation" | "dead_gap" | "winter";
export type MeasureType =
  | "ACCELERATE_RIVER"
  | "LIGHTERAGE"
  | "REALLOCATE_VESSEL"
  | "WINTER_ROAD"
  | "AVIATION_LAST_RESORT";

export interface RegionItem {
  region_id: string;
  name: string;
  short_name: string;
  year: number;
  rivers: string[];
  center: { lat: number; lon: number; zoom: number };
  planned_tons: number;
  delivered_fact_tons: number;
  fact_completion_pct: number;
  provenance: Provenance;
}

export interface TimelinePoint {
  period: string;
  depth_cm: number;
}

export interface ForecastNode {
  node_id: string;
  node_name: string;
  river: string;
  lat: number;
  lon: number;
  limiting_shoal: string;
  hydropost_status: string;
  normal_depth_cm: number;
  forecast_min_depth_cm: number;
  required_loaded_draft_cm: number;
  lighterage_draft_cm: number;
  depth_deficit_cm: number;
  navigable_window_days: number;
  disruption_probability: number;
  risk_level: RiskLevel;
  timeline: TimelinePoint[];
  provenance: Provenance;
}

export interface RegionForecast {
  region_id: string;
  region_name: string;
  freeze_up_date: string;
  winter_road_open_date: string;
  dead_gap_days: number;
  overall_disruption_probability: number;
  overall_risk_level: RiskLevel;
  nodes: ForecastNode[];
  metrics: {
    model_type: string;
    horizon_days: number;
    mae_depth_cm: number;
    roc_auc_disruption: number;
    data_sources: string[];
    provenance: Provenance;
  };
}

export interface RerouteRequest {
  water_drop_cm: number;
  early_warning_days: number;
  storm_disruption: boolean;
  allow_lighterage: boolean;
  allow_winter_road: boolean;
  scenario: "baseline" | "optimistic";
}

export interface RerouteAction {
  node_id: string;
  node_name: string;
  river: string;
  measure_type: MeasureType;
  measure_label_ru: string;
  cargo_category: 1 | 2;
  tons: number;
  cost_mln_rub: number;
  lead_time_days: number;
  physical_depth_cm?: number;
  required_draft_cm?: number;
  explanation_ru: string;
  provenance: Provenance;
}

export interface CorporateFleetMetrics {
  carrier_name: string;
  demurrage_rate_rub_per_day: number;
  saved_vessel_days: number;
  demurrage_saving_mln_rub: number;
  fleet_load_factor_pct: number;
  provenance: Provenance;
}

export interface RerouteSummary {
  total_planned_tons: number;
  delivered_tons: number;
  completion_pct: number;
  cat1_planned_tons: number;
  cat1_delivered_tons: number;
  cat1_completion_pct: number;
  cat1_timely_pre_freeze_tons?: number;
  cat1_timely_pre_freeze_pct?: number;
  total_cost_mln_rub: number;
  lighterage_tons: number;
  winter_road_tons: number;
  aviation_tons: number;
  aviation_flights_count: number;
  provenance: Provenance;
}

export interface ReroutePlan {
  region_id: string;
  region_name: string;
  scenario: string;
  forecast_coupled?: boolean;
  request: RerouteRequest;
  summary: RerouteSummary;
  fleet_metrics?: CorporateFleetMetrics;
  actions: RerouteAction[];
}

export interface CounterfactualLever {
  id: string;
  title_ru: string;
  counterfactual_label_ru: string;
  cost_saving_mln_rub: number;
  avia_flights_saved: number;
  avia_tons_saved: number;
  counterfactual_cost_mln_rub: number;
  explanation_ru: string;
  provenance: Provenance;
}

export interface CounterfactualResponse {
  region_id: string;
  scenario: string;
  base_summary: RerouteSummary;
  fleet_metrics?: CorporateFleetMetrics;
  levers: CounterfactualLever[];
  provenance: Provenance;
}

export interface Compare2026Response {
  region_id: string;
  region_name: string;
  as_was_2026: {
    summary_ru: string;
    planned_tons: number;
    river_delivered_tons: number;
    river_completion_pct: number;
    shortfall_tons: number;
    emergency_aviation_tons: number;
    emergency_aviation_flights: number;
    estimated_total_cost_mln_rub: number;
    extra_emergency_cost_mln_rub: number;
    provenance: Provenance;
    provenance_notes: string;
  };
  baseline_scenario: ReroutePlan;
  optimistic_scenario: ReroutePlan;
  deltas: {
    baseline_cost_saving_mln_rub: number;
    optimistic_cost_saving_mln_rub: number;
    baseline_avia_flights_avoided: number;
    optimistic_avia_flights_avoided: number;
    cat1_completion_baseline_pct: number;
    cat1_completion_optimistic_pct: number;
    demurrage_saving_baseline_mln_rub?: number;
    provenance: Provenance;
  };
}

export interface ShadowStage {
  stage: string;
  period: string;
  mode: string;
  fgis_write: boolean;
  pdn_152fz: boolean;
  deliverable: string;
  kpi: string;
}

export interface ExportContractResponse {
  contract_version: string;
  generated_at_utc: string;
  deployment_mode: string;
  fgis_modification_required: boolean;
  standards?: string[];
  update_schedule: {
    hydrometeo_ingest: string;
    satellite_dzz_ingest: string;
    reroute_trigger: string;
  };
  input_contract: {
    required_fields: string[];
    closed_government_data_required: boolean;
  };
  shadow_mode_roadmap?: ShadowStage[];
  output_payload: Record<string, unknown>;
}

export interface ContractValidationResponse {
  valid: boolean;
  passed_count: number;
  total_checks: number;
  checks: { rule: string; passed: boolean; detail: string }[];
  errors: string[];
}

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json() as Promise<T>;
}

async function postJson<T>(url: string, body: unknown): Promise<T> {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json() as Promise<T>;
}

export const api = {
  regions: (season: SeasonFilter = "all") =>
    getJson<RegionItem[]>(`/api/regions?season=${season}`),
  forecast: (rid: string, waterDropCm: number, season: SeasonFilter = "all") =>
    getJson<RegionForecast>(
      `/api/regions/${rid}/forecast?water_drop_cm=${waterDropCm}&season=${season}`
    ),
  reroute: (rid: string, req: RerouteRequest, season: SeasonFilter = "all") =>
    postJson<ReroutePlan>(`/api/regions/${rid}/reroute?season=${season}`, req),
  counterfactuals: (rid: string, req: RerouteRequest) =>
    postJson<CounterfactualResponse>(`/api/regions/${rid}/counterfactuals`, req),
  compare2026: (rid: string) =>
    getJson<Compare2026Response>(`/api/regions/${rid}/compare-2026`),
  exportContract: (rid: string) =>
    getJson<ExportContractResponse>(`/api/regions/${rid}/export-contract`),
  validateContract: (payload: unknown) =>
    postJson<ContractValidationResponse>("/api/validate-contract", payload),
  exportCsvUrl: (rid: string, req: RerouteRequest, season: SeasonFilter = "all") => {
    const qs = new URLSearchParams({
      scenario: req.scenario,
      water_drop_cm: String(req.water_drop_cm),
      early_warning_days: String(req.early_warning_days),
      allow_lighterage: String(req.allow_lighterage),
      allow_winter_road: String(req.allow_winter_road),
      storm_disruption: String(req.storm_disruption),
      season,
    });
    return `/api/regions/${rid}/export-csv?${qs.toString()}`;
  },
};

export const fmt = (n: number) =>
  new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 }).format(n);

export const cleanNodeShort = (name: string) =>
  name
    .split("(")[0]
    .split("/")[0]
    .trim()
    .replace(/^8 отдалённых посёлков /, "");

export const RISK_LABEL_RU: Record<RiskLevel, string> = {
  CRITICAL: "Критический",
  HIGH: "Высокий",
  MEDIUM: "Средний",
  LOW: "Низкий",
};
