export type Provenance = "FACT_2026" | "MODEL" | "ASSUMPTION";
export type RiskLevel = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
export type SeasonFilter = "all" | "navigation" | "dead_gap" | "winter";
export type MeasureType =
  | "ACCELERATE_RIVER"
  | "LIGHTERAGE"
  | "REALLOCATE_VESSEL"
  | "WINTER_ROAD"
  | "AVIATION_LAST_RESORT"
  | "UNMET_DEMAND";

export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  regions_loaded: number;
  geo_files_ready: boolean;
  frontend_ready: boolean;
  precomputed_loaded?: boolean;
  precomputed_sha256?: string | null;
  precomputed_regions?: string[];
}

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
  sentinel_available?: boolean;
  total_arctic_fleet_vessels?: number | null;
  affected_vessels_count?: number | null;
  provenance: Provenance;
}

export interface TimelinePoint {
  period: string;
  depth_cm: number;
  depth_p02_cm?: number | null;
  depth_p05_cm?: number | null;
  depth_p10_cm?: number | null;
  depth_p50_cm?: number | null;
  depth_p90_cm?: number | null;
}

export interface SensorHealthInfo {
  status: string;
  data_health_score?: number;
  flatline_detected?: boolean;
  active_source_chain?: string[];
  cusum_early_drop_signal?: boolean;
  cusum_trigger_date?: string | null;
  summary_ru?: string;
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
  forecast_depth_p10_cm?: number | null;
  forecast_depth_p90_cm?: number | null;
  forecast_depth_p05_cm?: number | null;
  forecast_depth_p02_cm?: number | null;
  depth_p05_cm?: number | null;
  depth_p02_cm?: number | null;
  forecast_min_discharge_m3s?: number | null;
  forecast_discharge_p10_m3s?: number | null;
  forecast_discharge_p90_m3s?: number | null;
  station_id?: string | null;
  station_match_method?: string | null;
  station_distance_km?: number | null;
  depth_provenance?: Provenance | null;
  required_loaded_draft_cm: number;
  lighterage_draft_cm: number;
  depth_deficit_cm: number;
  navigable_window_days: number;
  disruption_probability: number;
  risk_level: RiskLevel;
  timeline: TimelinePoint[];
  sensor_health?: SensorHealthInfo | null;
  provenance: Provenance;
}

export interface ValidationSplitMetrics {
  mae_depth_cm?: number | null;
  rmse_depth_cm?: number | null;
  mae_log_q?: number | null;
  rmse_log_q?: number | null;
  mae_discharge_m3s?: number | null;
  roc_auc_disruption?: number | null;
  pr_auc_disruption?: number | null;
  brier_score?: number | null;
  coverage_p10_p90?: number | null;
  coverage_p05_lower?: number | null;
  coverage_p02_lower?: number | null;
  nse_depth?: number | null;
  pinball_p10?: number | null;
  pinball_p50?: number | null;
  pinball_p90?: number | null;
  ece_disruption?: number | null;
  naive_persistence_mae_depth_cm_overall?: number | null;
  naive_persistence_roc_auc_overall?: number | null;
  vs_naive_persistence_mae_depth_gain_pct?: number | null;
}

export interface ForecastMetrics {
  model_type: string;
  selected_regression_model?: string;
  selected_classification_model?: string;
  horizon_days: number;
  mae_depth_cm: number | null;
  rmse_depth_cm?: number | null;
  mae_log_q?: number | null;
  rmse_log_q?: number | null;
  mae_discharge_m3s?: number | null;
  roc_auc_disruption: number | null;
  pr_auc_disruption?: number | null;
  brier_score?: number | null;
  coverage_p10_p90?: number | null;
  coverage_p05_lower?: number | null;
  coverage_p02_lower?: number | null;
  nse_depth?: number | null;
  pinball_p10?: number | null;
  pinball_p50?: number | null;
  pinball_p90?: number | null;
  ece_disruption?: number | null;
  data_sources: string[];
  planned_integrations?: string[];
  val_2025?: ValidationSplitMetrics | null;
  test_2026?: ValidationSplitMetrics | null;
  overall_val_2025?: ValidationSplitMetrics | null;
  overall_test_2026?: ValidationSplitMetrics | null;
  provenance: Provenance;
}

export interface RegionForecast {
  region_id: string;
  region_name: string;
  as_of_date?: string | null;
  freeze_up_date: string;
  winter_road_open_date: string;
  dead_gap_days: number;
  storm_date?: string | null;
  disruption_type?: string | null;
  disruption_date?: string | null;
  disruption_label_ru?: string | null;
  sentinel_available?: boolean;
  computed_lead_warning_days?: number | null;
  first_alert_date?: string | null;
  cusum_early_drop_date?: string | null;
  cusum_anchor_method?: string | null;
  cusum_historical_trigger_rate_2015_2025?: number | null;
  cusum_historical_triggered_2015_2025?: number | null;
  cusum_historical_seasons_2015_2025?: number | null;
  cusum_non_drought_far_2015_2025?: number | null;
  cusum_note_ru?: string | null;
  crisis_peak_date?: string | null;
  hydro_onset_date?: string | null;
  hydro_trough_date?: string | null;
  historical_disruption_date?: string | null;
  lead_days_to_hydro_onset?: number | null;
  lead_days_to_historical_disruption?: number | null;
  lead_warning_note_ru?: string | null;
  alert_threshold?: number | null;
  summer_false_alarm_rate?: number | null;
  predicted_breakup_date?: string | null;
  predicted_freeze_up_date?: string | null;
  predicted_winter_road_open_date?: string | null;
  predicted_dead_gap_days?: number | null;
  ice_forecast_method?: string | null;
  ice_forecast_provenance?: Provenance | null;
  fact_freeze_up_date?: string | null;
  fact_winter_road_open_date?: string | null;
  fact_dates_provenance?: Provenance | null;
  overall_disruption_probability: number;
  overall_risk_level: RiskLevel;
  nodes: ForecastNode[];
  season_filter?: SeasonFilter;
  season_meta?: {
    season: string;
    label_ru: string;
    corridor_kinds?: string[];
  } | null;
  metrics: ForecastMetrics;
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
  cargo_category: 1 | 2 | 3;
  tons: number;
  cost_mln_rub: number;
  lead_time_days: number;
  physical_depth_cm?: number;
  required_draft_cm?: number;
  under_keel_clearance_cm?: number;
  return_depth_cm?: number;
  required_empty_draft_cm?: number;
  voyages_count?: number;
  explanation_ru: string;
  provenance: Provenance;
}

export interface ShadowPriceItem {
  constraint_id: string;
  category:
    | "fleet_capacity"
    | "expedite_window"
    | "dead_gap_411fz"
    | "node_cat1_marginal"
    | "shoal_draft_bottleneck";
  node_id?: string | null;
  label_ru: string;
  shadow_price_rub_per_unit: number;
  unit: string;
  is_binding: boolean;
  slack_value: number;
  explanation_ru: string;
  provenance: Provenance;
}

export interface RejectedMeasure {
  node_id: string;
  node_name: string;
  measure_type: MeasureType;
  reason_code:
    | "LOADED_DRAFT_BLOCKED"
    | "EMPTY_RETURN_DRAFT_BLOCKED"
    | "STORM_SURGE_BLOCKED"
    | "DISABLED_BY_REQUEST"
    | "CAPACITY_EXHAUSTED";
  available_depth_cm: number;
  required_depth_cm: number;
  reason_ru: string;
  provenance: Provenance;
}

export interface NodeRiskProfile {
  node_id: string;
  node_name: string;
  normal_depth_cm: number;
  depth_p50_cm: number;
  depth_p10_cm: number;
  depth_p05_cm: number;
  depth_p02_cm: number;
  storm_surge_cm: number;
  effective_trough_p05_cm: number;
  effective_trough_p02_cm: number;
  accel_return_depth_cm: number;
  lgt_return_depth_cm: number;
  std_loaded_req_cm: number;
  std_empty_req_cm: number;
  lgt_loaded_req_cm: number;
  lgt_empty_req_cm: number;
  tpc_load_ratio: number;
  tpc_derated_loaded_draft_cm?: number;
  outbound_depth_basis?: string;
  return_depth_basis?: string;
  dead_gap_protected_cat1_pct: number;
  provenance: Provenance;
}

export interface RobustnessScenarioResult {
  scenario_id?: string;
  label_ru?: string;
  cost_mln_rub?: number;
  allocation_changed?: boolean;
  max_mode_shift_tons?: number;
}

export interface RobustnessSummary {
  tariff_shift_pct: number;
  cost_minus_shift_mln_rub: number;
  cost_base_mln_rub: number;
  cost_plus_shift_mln_rub: number;
  allocation_invariant: boolean;
  status: "ROBUST" | "SENSITIVE";
  perturbation_mode?: string;
  changed_scenarios?: string[];
  scenarios_tested?: number;
  scenarios?: RobustnessScenarioResult[];
  summary_ru: string;
  provenance: Provenance;
}

export interface SolverDiagnostics {
  backend: "scipy_highs_milp" | "deterministic_fallback";
  status: "OPTIMAL" | "FEASIBLE_FALLBACK" | "INFEASIBLE_REFUSAL";
  milp_variables_count: number;
  milp_integer_variables_count: number;
  milp_constraints_count: number;
  mip_gap: number;
  groundings_count: number;
  empty_return_checks_passed: number;
  dead_gap_cat1_protected: boolean;
  mass_balance_error_tons: number;
  mandate_guard_passed: boolean;
  mandate_guard_breaches: string[];
  mandate_guard_warnings?: string[];
  provenance: Provenance;
}

export interface CorporateFleetMetrics {
  carrier_name: string;
  demurrage_rate_rub_per_day: number;
  saved_vessel_days: number;
  demurrage_saving_mln_rub: number;
  fleet_load_factor_pct: number;
  cost_basis_ru?: string;
  provenance: Provenance;
}

export interface RerouteSummary {
  total_planned_tons: number;
  delivered_tons: number;
  completion_pct: number;
  unmet_tons?: number;
  unmet_cat2_tons?: number;
  cat1_planned_tons: number;
  cat1_delivered_tons: number;
  cat1_completion_pct: number;
  cat1_timely_pre_freeze_tons?: number;
  cat1_timely_pre_freeze_pct?: number;
  transport_cost_mln_rub?: number;
  unmet_penalty_mln_rub?: number;
  total_cost_mln_rub: number;
  accelerated_river_tons?: number;
  reallocated_vessel_tons?: number;
  lighterage_tons: number;
  winter_road_tons: number;
  aviation_tons: number;
  aviation_flights_count: number;
  groundings_count?: number;
  provenance: Provenance;
}

export interface ReroutePlan {
  region_id: string;
  region_name: string;
  scenario: string;
  scenario_label_ru?: string;
  scenario_uplift_provenance?: Provenance;
  forecast_coupled?: boolean;
  solver_backend?: "scipy_highs_milp" | "deterministic_fallback";
  solver_status?: "OPTIMAL" | "FEASIBLE_FALLBACK" | "INFEASIBLE_REFUSAL";
  request: RerouteRequest;
  summary: RerouteSummary;
  fleet_metrics?: CorporateFleetMetrics;
  counterfactuals?: CounterfactualLever[];
  shadow_prices?: ShadowPriceItem[];
  rejected_measures?: RejectedMeasure[];
  risk_profile?: NodeRiskProfile[];
  robustness?: RobustnessSummary | null;
  solver_diagnostics?: SolverDiagnostics | null;
  actions: RerouteAction[];
}

export interface CounterfactualLever {
  id: string;
  lever?: string;
  title_ru: string;
  label_ru?: string;
  counterfactual_label_ru: string;
  cost_saving_mln_rub: number;
  cost_delta_mln_rub?: number;
  avia_flights_saved: number;
  aviation_flights_delta?: number;
  avia_tons_saved: number;
  unmet_tons_delta?: number;
  counterfactual_cost_mln_rub: number;
  direction?: "saving" | "disruption_cost";
  explanation_ru: string;
  provenance: Provenance;
}

export interface CounterfactualResponse {
  region_id: string;
  scenario: string;
  base_summary: RerouteSummary;
  fleet_metrics?: CorporateFleetMetrics;
  levers: CounterfactualLever[];
  shadow_prices?: ShadowPriceItem[];
  provenance: Provenance;
}

export interface Compare2026Response {
  region_id: string;
  region_name: string;
  sentinel_available?: boolean;
  scenario_labels_ru?: Record<string, string>;
  baseline_scenario_label_ru?: string;
  optimistic_scenario_label_ru?: string;
  as_was_2026: {
    summary_ru: string;
    planned_tons: number;
    river_delivered_tons: number;
    river_completion_pct: number;
    shortfall_tons: number;
    emergency_aviation_tons: number;
    emergency_aviation_flights: number;
    emergency_aviation_cost_mln_rub?: number | null;
    estimated_total_cost_mln_rub: number;
    extra_emergency_cost_mln_rub: number;
    climate_dead_gap_days?: number | null;
    logistics_cutoff_gap_days?: number | null;
    field_provenance?: Record<string, Provenance>;
    provenance: Provenance;
    provenance_notes: string;
  };
  baseline_scenario: ReroutePlan;
  optimistic_scenario: ReroutePlan;
  deltas: {
    baseline_cost_saving_mln_rub: number;
    optimistic_cost_saving_mln_rub: number;
    baseline_aviation_cost_saving_mln_rub?: number | null;
    optimistic_aviation_cost_saving_mln_rub?: number | null;
    baseline_avia_flights_avoided: number;
    optimistic_avia_flights_avoided: number;
    cat1_completion_baseline_pct: number;
    cat1_timely_baseline_pct?: number;
    cat1_completion_optimistic_pct: number;
    cat1_timely_optimistic_pct?: number | null;
    demurrage_saving_baseline_mln_rub?: number;
    demurrage_saving_optimistic_mln_rub?: number | null;
    provenance: Provenance;
  };
}

export interface SensitivityGridCell {
  water_drop_cm: number;
  early_warning_days: number;
  total_cost_mln_rub: number;
  aviation_flights: number;
  lighterage_tons?: number;
  cat1_timely_pre_freeze_pct?: number;
  groundings?: number;
  solve_ms?: number;
}

export interface ForecastBiasSensitivityRow {
  bias_cm: number;
  total_cost_mln_rub: number;
  delta_cost_mln_rub: number;
  aviation_flights: number;
  groundings?: number;
}

export interface RegionSensitivityResponse {
  region_id?: string;
  generated_at?: string;
  water_drop_values: number[];
  lead_days_values: number[];
  grid: SensitivityGridCell[];
  forecast_bias_sensitivity?: ForecastBiasSensitivityRow[];
  latency_p50_ms?: number;
  latency_p95_ms?: number;
  computed_lead_warning_days?: number | null;
  first_alert_date?: string | null;
  provenance?: Provenance;
}

export interface SentinelSceneMeta {
  stac_id: string;
  date: string;
  cloud_cover_pct: number;
  bbox_cloud_cover_pct?: number;
  water_pixel_ratio: number;
  water_area_km2?: number;
  water_width_proxy_m: number;
  phase: string;
}

export interface SentinelDeltaMeta {
  water_area_change_pct: number;
  width_change_pct: number;
  exposed_shoals_km2?: number;
  days_between: number;
  summary_ru: string;
}

export interface SentinelEvenkiaResponse {
  region_id: string;
  location: string;
  source: string;
  bbox: number[];
  asset_image: string;
  repo_image_path?: string;
  mgrs_tile?: string;
  bbox_area_km2?: number;
  transects_count?: number;
  high_water: SentinelSceneMeta;
  low_water: SentinelSceneMeta;
  delta: SentinelDeltaMeta;
  methodology: string;
  provenance: string;
  generated_at_utc?: string;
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
  security_boundaries?: {
    pdn_152fz_processed: boolean;
    fgis_write_back: boolean;
    fstec_17_required_for_pilot: boolean;
    closed_government_data_required: boolean;
    offline_capable: boolean;
  };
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
  health: () => getJson<HealthResponse>("/api/health"),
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
  sensitivity: async (rid: string): Promise<RegionSensitivityResponse | null> => {
    try {
      const r = await fetch(`/api/regions/${rid}/sensitivity`);
      if (!r.ok) return null;
      const data = (await r.json()) as RegionSensitivityResponse;
      if (!data || !Array.isArray(data.grid) || data.grid.length === 0) return null;
      return data;
    } catch {
      return null;
    }
  },
  exportContract: (rid: string, req?: RerouteRequest) => {
    if (!req) {
      return getJson<ExportContractResponse>(`/api/regions/${rid}/export-contract`);
    }
    const qs = new URLSearchParams({
      scenario: req.scenario,
      water_drop_cm: String(req.water_drop_cm),
      early_warning_days: String(req.early_warning_days),
      allow_lighterage: String(req.allow_lighterage),
      allow_winter_road: String(req.allow_winter_road),
      storm_disruption: String(req.storm_disruption),
    });
    return getJson<ExportContractResponse>(
      `/api/regions/${rid}/export-contract?${qs.toString()}`
    );
  },
  validateContract: (payload: unknown) =>
    postJson<ContractValidationResponse>("/api/validate-contract", payload),
  sentinel: async (rid: string): Promise<SentinelEvenkiaResponse | null> => {
    try {
      const r = await fetch(`/api/sentinel/${encodeURIComponent(rid)}`);
      if (!r.ok) return null;
      return (await r.json()) as SentinelEvenkiaResponse;
    } catch {
      return null;
    }
  },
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

export const fmtInt = (n: number) =>
  new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 0 }).format(n);

export const fmt2 = (n: number) =>
  new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 }).format(n);

export const fmtSigned = (n: number): string => {
  const rounded = Math.round(n * 10) / 10;
  if (rounded > 0) return `+${fmt(rounded)}`;
  if (rounded < 0) return `−${fmt(Math.abs(rounded))}`;
  return "0";
};

export const fmtWaterDrop = (cm: number): string => (cm > 0 ? `−${cm} см` : "0 см");

export const fmtShadowPrice = (rub: number, unit: string): string => {
  const abs = Math.abs(rub);
  if (abs >= 1_000_000) {
    return `${fmt2(rub / 1_000_000)} млн ${unit}`;
  }
  return `${fmtInt(Math.round(rub))} ${unit}`;
};

export const formatPeriodShort = (period: string): string =>
  period
    .replace(" (нач.)", "")
    .replace(" (шторм)", " шторм")
    .replace(" (лёд)", " лёд")
    .replace(" (1-15)", " I")
    .replace(" (16-31)", " II")
    .replace("Прогноз (14 сут)", "Прогн. 14с");

export const SCENARIO_LABEL_RU: Record<"baseline" | "optimistic", string> = {
  baseline: "Осторожный (14 сут)",
  optimistic: "Базовый (21 сут + ДЗЗ)",
};

export const SCENARIO_SHORT_RU: Record<"baseline" | "optimistic", string> = {
  baseline: "Осторожный (14с)",
  optimistic: "Базовый (21с+ДЗЗ)",
};

export function scenarioLabelForRegion(
  scenario: "baseline" | "optimistic",
  sentinelAvailable?: boolean,
  explicitLabel?: string | null
): string {
  if (explicitLabel && explicitLabel.trim()) return explicitLabel.trim();
  if (scenario === "baseline") return "Осторожный (14 сут)";
  return sentinelAvailable ? "Базовый (21 сут + ДЗЗ)" : "Базовый (21 сут)";
}

export function scenarioShortForRegion(
  scenario: "baseline" | "optimistic",
  sentinelAvailable?: boolean
): string {
  if (scenario === "baseline") return "Осторожный (14с)";
  return sentinelAvailable ? "Базовый (21с+ДЗЗ)" : "Базовый (21с)";
}

export const SEASON_LABEL_RU: Record<SeasonFilter, string> = {
  all: "Весь сезон",
  navigation: "Навигация",
  dead_gap: "Мёртвый зазор",
  winter: "Автозимник",
};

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
