export type Provenance = "FACT_2026" | "MODEL" | "ASSUMPTION";
export type RiskLevel = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
export type SeasonFilter = "all" | "navigation" | "dead_gap" | "winter";
export type MeasureType =
  | "ACCELERATE_RIVER"
  | "LIGHTERAGE"
  | "PARTIAL_LOAD"
  | "REALLOCATE_VESSEL"
  | "WINTER_ROAD"
  | "AVIATION_LAST_RESORT"
  | "UNMET_DEMAND"
  | "DEFERRED";

export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  regions_loaded: number;
  geo_files_ready: boolean;
  frontend_ready: boolean;
  precomputed_loaded?: boolean;
  precomputed_sha256?: string | null;
  precomputed_regions?: string[];
  model_bundle_sha256?: string | null;
  ops_storage_ready?: boolean;
  applicability_boundaries_ru?: string[];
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
  is_dynamic?: boolean;
  total_arctic_fleet_vessels?: number | null;
  affected_vessels_count?: number | null;
  provenance: Provenance;
  /** Fleet type catalog straight from regions_2026.json (capacity_tons never hardcoded in the UI). */
  fleet?: RegionFleetItem[];
  /** Delivery node / settlement catalog of the region. */
  nodes?: RegionNodeCatalogItem[];
}

export interface RegionFleetItem {
  type: string;
  name: string;
  capacity_tons: number;
  max_seasonal_capacity_tons?: number | null;
  draft_loaded_cm?: number | null;
  provenance: Provenance;
}

export interface RegionNodeCatalogItem {
  node_id: string;
  name: string;
  river: string;
  population?: number | null;
  demand_cat1_tons?: number | null;
  demand_cat2_tons?: number | null;
  delivered_fact_tons?: number | null;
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

export interface ForecastDay {
  date: string;
  h: number;
  depth_p75_cm?: number;
  depth_p50_cm: number;
  depth_p25_cm?: number;
  depth_p10_cm: number;
  depth_p05_cm: number;
  depth_p02_cm: number;
  depth_p01_cm: number;
  p_below_std_draft: number;
  p_below_lgt_draft: number;
  passable_std_at_p05: boolean;
  passable_lgt_at_p05: boolean;
}

export interface IceRoadClassOpening {
  required_ice_cm: number;
  p10_date: string;
  p50_date: string;
  p90_date: string;
  climatology_p50_date: string;
  delay_vs_climatology_days: number;
  prob_ready_by_dec15: number;
  prob_ready_by_jan01: number;
  gap_after_freeze_days?: number | null;
}

export interface IceRoadReadiness {
  point_id: string;
  river: string;
  as_of_date: string;
  winter_season_start: string;
  observed_days_in_winter: number;
  observed_fdd: number;
  observed_ice_cm: number;
  climatology_years: number;
  opening_dates: Record<string, IceRoadClassOpening>;
  provenance: Provenance;
}

export interface StormDowntimePointSummary {
  point_id: string;
  river: string;
  observed_wind_ms: number | null;
  observed_gust_ms: number | null;
  expected_storm_days_14d: number;
  max_storm_prob_14d: number;
}

export interface StormDowntimeRisk extends StormDowntimePointSummary {
  as_of_date: string;
  wind_threshold_ms: number;
  gust_threshold_ms: number;
  days: Array<{
    date: string;
    h: number;
    prob_storm_downtime: number;
    climatology_prob: number;
  }>;
  by_point?: Record<string, StormDowntimePointSummary>;
  provenance: Provenance;
}

export interface QuantileValues<T> {
  p10: T;
  p50: T;
  p90: T;
}

export interface ForecastRouteSegment {
  segment_id: string;
  name_ru: string;
  kind: string;
  transit_offset_days: number;
  bulletin_section?: string | null;
  anchor?: {
    date: string;
    depth_cm: number;
    source: "FACT_2026" | "ASSUMPTION";
    method?: string;
    age_days?: number | null;
  } | null;
  days?: ForecastDay[];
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
  days?: ForecastDay[];
  route?: ForecastRouteSegment[];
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
  dangerous_miss_rate?: number | null;
  false_alarm_rate?: number | null;
  coverage_by_quantile?: Record<string, Record<string, number>> | null;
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
  issued_at?: string | null;
  model_version?: string | null;
  scenario?: { water_drop_cm: number; provenance: Provenance } | null;
  freeze_up_forecast?: (QuantileValues<string> & { proxy?: string; provenance: Provenance }) | null;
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
  ice_road_readiness?: IceRoadReadiness | null;
  storm_downtime_risk?: StormDowntimeRisk | null;
  ice_forecast_method?: string | null;
  ice_forecast_provenance?: Provenance | null;
  fact_freeze_up_date?: string | null;
  fact_winter_road_open_date?: string | null;
  fact_dates_provenance?: Provenance | null;
  overall_disruption_probability: number;
  overall_risk_level: RiskLevel;
  provenance?: Provenance;
  nodes: ForecastNode[];
  season_filter?: SeasonFilter;
  season_meta?: {
    season: string;
    label_ru: string;
    corridor_kinds?: string[];
  } | null;
  model_bundle_sha256?: string | null;
  applicability_boundaries_ru?: string[];
  metrics: ForecastMetrics;
}

export interface RerouteRequest {
  as_of_date?: string | null;
  water_drop_cm: number;
  early_warning_days: number;
  storm_disruption: boolean;
  allow_lighterage: boolean;
  allow_winter_road: boolean;
  scenario: "baseline" | "optimistic";
  excluded_actions?: string[];
  node_caps?: Record<string, Record<string, number>>;
  pareto_mode?: boolean;
  wind_speed_ms?: number;
  wind_direction_deg?: number;
  fuel_shortage_pct?: number;
  vessel_breakdown_count?: number;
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
  departure_date?: string | null;
  arrival_date?: string | null;
  load_fraction?: number | null;
  passage_checks?: PassageCheck[];
  return_passage_checks?: PassageCheck[];
}

export interface PassageCheck {
  segment_id: string;
  date: string;
  depth_p05_cm: number;
  depth_cm?: number;
  gate_quantile?: string;
  risk_quantile?: number | null;
  required_cm: number;
  binding?: boolean;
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
  wind_setdown_cm?: number;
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
  deferred_tons?: number;
  unmet_cat2_tons?: number;
  cat1_planned_tons: number;
  cat1_delivered_tons: number;
  cat1_deferred_tons?: number;
  cat1_completion_pct: number;
  cat1_timely_pre_freeze_tons?: number;
  cat1_timely_pre_freeze_pct?: number;
  transport_cost_mln_rub?: number;
  unmet_penalty_mln_rub?: number;
  risk_penalty_mln_rub?: number;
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
  explain_basis?: string | null;
  explain_as_of_date?: string | null;
  explain_base_cost_mln_rub?: number | null;
  solver_diagnostics?: SolverDiagnostics | null;
  plan_sha256?: string | null;
  pareto_portfolio?: ParetoStrategy[];
  actions: RerouteAction[];
  already_delivered_tons?: Record<string, number> | number | null;
  remaining_demand_tons?: Record<string, number> | number | null;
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
  primary_horizon_days?: number;
  rolling_risk_quantile?: number | null;
  rolling_days?: number | null;
  failed_trips?: number | null;
  actual_depth_source?: string | null;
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
  optimistic_scenario?: ReroutePlan;
  deltas: {
    baseline_cost_saving_mln_rub: number;
    optimistic_cost_saving_mln_rub?: number;
    baseline_aviation_cost_saving_mln_rub?: number | null;
    optimistic_aviation_cost_saving_mln_rub?: number | null;
    baseline_avia_flights_avoided: number;
    optimistic_avia_flights_avoided?: number;
    cat1_completion_baseline_pct: number;
    cat1_timely_baseline_pct?: number;
    cat1_completion_optimistic_pct?: number;
    cat1_timely_optimistic_pct?: number | null;
    demurrage_saving_baseline_mln_rub?: number;
    demurrage_saving_optimistic_mln_rub?: number | null;
    cost_comparison_basis_ru?: string | null;
    status_quo_total_cost_mln_rub?: number | null;
    carrier_k1_saving_baseline_mln_rub?: number | null;
    carrier_k1_saving_optimistic_mln_rub?: number | null;
    budget_k2_saving_baseline_mln_rub?: number | null;
    budget_k2_saving_optimistic_mln_rub?: number | null;
    baseline_avia_flights_avoided_vs_status_quo?: number | null;
    optimistic_avia_flights_avoided_vs_status_quo?: number | null;
    provenance: Provenance;
  };
  status_quo_2026?: StatusQuo2026 | null;
  scenario_runs?: Record<string, SeasonRunSummary>;
}

export interface SeasonRunSummary {
  switch_date?: string | null;
  total_cost_mln_rub: number;
  freight_cost_mln_rub: number;
  demurrage_cost_mln_rub: number;
  unmet_penalty_mln_rub: number;
  river_tons: number;
  lighterage_tons: number;
  winter_road_tons: number;
  aviation_tons: number;
  aviation_flights: number;
  unmet_tons: number;
  failed_trips_loaded: number;
  failed_trips_empty_return: number;
  idle_vessel_days: number;
  actual_depth_source_counts?: Record<string, number>;
  cat1_timely_pre_freeze_pct: number;
  risk_quantile?: number | null;
}

export interface StatusQuo2026 extends SeasonRunSummary {
  label_ru: string;
  calibration_vs_fact_ru: string;
  provenance: Provenance;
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
  optical_cloud_cover_pct?: number;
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

export interface SentinelSarCorridorMeta {
  corridor_id: string;
  corridor_name: string;
  river: string;
  bbox: number[];
  scene_id: string;
  date_utc: string;
  reference_scene_id?: string;
  reference_date_utc?: string;
  orbit_direction?: string;
  relative_orbit?: number;
  polarizations?: string[];
  concurrent_s2_cloud_pct?: number;
  shoals_count: number;
  total_shoal_area_km2: number;
  stage1_candidate_px?: number;
  stage2_outliers_removed?: number;
  lakes_excluded_px?: number;
  provenance?: string;
}

export interface SentinelSarRadarMeta {
  provenance?: string;
  collection?: string;
  detector?: string;
  polarizations?: string[];
  orbit_direction?: string;
  relative_orbit?: number;
  reference_scene_id?: string;
  reference_date_utc?: string;
  scene_id?: string;
  date_utc?: string;
  concurrent_s2_cloud_pct?: number;
  optical_cloud_note_ru?: string;
  shoals_geojson_path?: string;
  shoals_geojson_url?: string;
  shoals_count?: number;
  total_shoal_area_km2?: number;
  stage2_outliers_removed?: number;
  corridors?: SentinelSarCorridorMeta[];
  generated_at_utc?: string;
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
  sar_radar?: SentinelSarRadarMeta | null;
  shoals_geojson_path?: string;
  shoals_geojson_url?: string;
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

export interface StressTestRequest {
  region_id: string;
  depth_shift_cm: number;
  freeze_shift_days: number;
  aviation_tariff_pct: number;
  wind_speed_ms?: number;
  wind_direction_deg?: number;
  fuel_shortage_pct?: number;
  vessel_breakdown_count?: number;
  scenario?: "baseline" | "optimistic";
}

export interface StressTestKpiSnapshot {
  total_cost_rub: number;
  total_cost_mln_rub: number;
  river_tons: number;
  standard_river_tons: number;
  accelerated_river_tons: number;
  lighterage_tons: number;
  winter_road_tons: number;
  aviation_tons: number;
  aviation_flights: number;
  deficit_tons: number;
  deferred_tons?: number;
  cat1_completion_pct: number;
  cat1_timely_pre_freeze_pct: number;
  navigable_days: number;
  groundings_count: number;
  freeze_up_date: string;
  dead_gap_days: number;
}

export interface StressDraftCrossSectionItem {
  node_id: string;
  node_name: string;
  river: string;
  limiting_shoal: string;
  hydropost_status: string;
  normal_depth_cm: number;
  baseline_depth_cm: number;
  stressed_depth_cm: number;
  depth_p10_cm: number;
  depth_p05_cm: number;
  depth_p02_cm: number;
  storm_surge_cm: number;
  wind_setdown_cm?: number;
  effective_trough_p05_cm: number;
  effective_trough_p02_cm: number;
  std_loaded_req_cm: number;
  std_empty_req_cm: number;
  lgt_loaded_req_cm: number;
  lgt_empty_req_cm: number;
  lgt_return_depth_cm: number;
  tpc_load_ratio: number;
  standard_passes: boolean;
  lighterage_passes: boolean;
  navigable_window_days: number;
  depth_deficit_cm: number;
}

export interface StressVoyageItem {
  node_id: string;
  node_name: string;
  river: string;
  measure_type: MeasureType;
  measure_label_ru: string;
  cargo_category: 1 | 2 | 3;
  tons: number;
  voyages_count: number;
  cost_mln_rub: number;
  lead_time_days: number;
  physical_depth_cm: number;
  required_draft_cm: number;
  explanation_ru: string;
}

export type StressStatusBadge =
  | "STABLE"
  | "ADAPTED"
  | "HIGH_STRESS"
  | "CRITICAL_AIRLIFT";

export interface StressTestResponse {
  region_id: string;
  region_name: string;
  scenario: "baseline" | "optimistic" | string;
  inputs: StressTestRequest;
  solver_backend: string;
  solver_status: string;
  solve_time_ms: number;
  total_time_ms: number;
  total_cost_rub: number;
  total_cost_mln_rub: number;
  baseline_cost_rub: number;
  baseline_cost_mln_rub: number;
  as_was_2026_cost_rub: number;
  comparison_base_cost_rub?: number;
  comparison_base?: "status_quo_2026" | "as_was_2026";
  delta_cost_rub: number;
  delta_cost_mln_rub: number;
  delta_cost_pct: number;
  savings_vs_baseline_rub: number;
  savings_vs_baseline_mln_rub: number;
  river_tons: number;
  aviation_tons: number;
  aviation_flights: number;
  winter_road_tons: number;
  lighterage_tons: number;
  deficit_tons: number;
  deferred_tons?: number;
  navigable_days: number;
  groundings_count: number;
  max_wind_setdown_cm?: number;
  water_fleet_capacity_factor?: number;
  motorized_fuel_capacity_factor?: number;
  baseline: StressTestKpiSnapshot;
  stressed: StressTestKpiSnapshot;
  draft_cross_section: StressDraftCrossSectionItem[];
  critical_shoal: StressDraftCrossSectionItem | null;
  voyages: StressVoyageItem[];
  rejected_measures: RejectedMeasure[];
  status_badge: StressStatusBadge;
  status_label_ru: string;
  explanation_ru: string;
  provenance: Provenance;
}

export interface WhatIfAgentRequest {
  region_id: string;
  query: string;
  scenario?: "baseline" | "optimistic";
}

export interface WhatIfParsedParams {
  region_id: string;
  depth_shift_cm: number;
  freeze_shift_days: number;
  aviation_tariff_pct: number;
  scenario: "baseline" | "optimistic" | string;
  region_switched: boolean;
  matched_rules: string[];
}

export interface WhatIfToolCall {
  name: string;
  arguments: StressTestRequest | Record<string, unknown>;
}

export type WhatIfStatus = "ok" | "unsure" | "refuse";
export type WhatIfEngine = "deterministic" | "local_slm" | "remote_llm" | string;
export type WhatIfToolName =
  | "run_stress_test"
  | "find_breaking_point"
  | "explain_decision"
  | "compare_counterfactuals"
  | "report_data_gap"
  | string;

export interface WhatIfProvenanceClaim {
  claim: string;
  value: string | number | null;
  source_key: string;
  provenance: Provenance | string;
  verified: boolean;
}

export interface A2UIBreakingPointCard {
  type: "breaking_point_card";
  title_ru: string;
  metric: string;
  threshold_cm: number | null;
  threshold_value?: number | string | null;
  target_limit?: number | string | null;
  region_id?: string;
  depth_shift_cm?: number;
  freeze_shift_days?: number;
  aviation_tariff_pct?: number;
  provenance?: Provenance | string;
  summary_ru?: string;
}

export interface A2UIDeltaKpiItem {
  label_ru: string;
  value: string | number;
  delta_str?: string | null;
  unit?: string | null;
  tone?: "ok" | "warn" | "danger" | "neutral" | string;
  provenance?: Provenance | string;
}

export interface A2UIDeltaKpis {
  type: "delta_kpis";
  title_ru: string;
  items: A2UIDeltaKpiItem[];
}

export interface A2UIApplyAction {
  type: "apply_action";
  label_ru: string;
  action_id: "apply_stress_to_map" | "reset_baseline" | string;
  payload?: {
    region_id?: string;
    depth_shift_cm?: number;
    freeze_shift_days?: number;
    aviation_tariff_pct?: number;
    scenario?: "baseline" | "optimistic" | string;
  };
}

export interface A2UICounterfactualTable {
  type: "counterfactual_table";
  title_ru: string;
  columns: string[];
  rows: Array<Array<string | number> | Record<string, unknown>>;
}

export interface A2UIRefusalCard {
  type: "refusal_card";
  status: "refuse" | "unsure" | string;
  reason_code?: string;
  reason_ru: string;
  fgis_write_back: boolean;
  missing_data_ru?: string;
}

export type A2UIWidget =
  | A2UIBreakingPointCard
  | A2UIDeltaKpis
  | A2UIApplyAction
  | A2UICounterfactualTable
  | A2UIRefusalCard;

export interface WhatIfAgentResponse {
  mode: "offline_deterministic" | "llm_tool_calling" | string;
  llm_model: string | null;
  query: string;
  parsed_params: WhatIfParsedParams;
  tool_call: WhatIfToolCall;
  stress_result: StressTestResponse | null;
  answer_ru: string;
  recommended_action_ru: string;
  suggested_queries: string[];
  provenance: Provenance;
  status?: WhatIfStatus;
  actual_engine?: WhatIfEngine;
  fgis_write_back?: boolean;
  selected_tool?: WhatIfToolName;
  tool_calls?: Array<{
    name: string;
    arguments?: Record<string, unknown>;
    [key: string]: unknown;
  }>;
  provenance_claims?: WhatIfProvenanceClaim[];
  coe_verified?: boolean;
  a2ui_widgets?: A2UIWidget[];
  breaking_point?: Record<string, unknown> | null;
  counterfactual_comparison?: Record<string, unknown> | null;
  decision_explanation?: Record<string, unknown> | null;
  data_gap?: Record<string, unknown> | null;
}

export type HitlRiskTier = "green" | "red";
export type Slo411Status = "PASS" | "WARN" | "BREACH";

export interface HitlQuoteRequest {
  /** Decision / forecast issue date YYYY-MM-DD (the date selected in the UI). */
  as_of_date?: string | null;
  scenario?: "baseline" | "optimistic";
  water_drop_cm?: number;
  early_warning_days?: number;
  storm_disruption?: boolean;
  allow_lighterage?: boolean;
  allow_winter_road?: boolean;
  excluded_actions: string[];
  node_caps?: Record<string, Record<string, number>>;
}

export interface HitlQuoteResponse {
  quote_id: string;
  region_id: string;
  scenario?: string;
  plan_sha256: string;
  baseline_sha256?: string;
  delta_cost_mln_rub: number;
  delta_cost_pct: number;
  delta_aviation_flights: number;
  delta_cat1_timely_pre_freeze_pct: number;
  delta_unmet_tons?: number;
  risk_tier: HitlRiskTier;
  critical_budget_impact?: boolean;
  requires_reason_confirmation: boolean;
  slo_411fz_status: Slo411Status;
  risk_reasons_ru?: string[];
  price_of_override_ru?: string;
  compute_ms?: number;
  fgis_write_back: boolean;
  excluded_actions?: string[];
  node_caps?: Record<string, Record<string, number>>;
  quoted_plan?: ReroutePlan;
  summary_ru?: string;
  provenance?: Provenance;
}

export interface HitlCommitRequest {
  quote_id: string;
  expected_plan_sha256: string;
  idempotency_key: string;
  approved_by?: string;
  reason_code?: string;
  reason_text?: string;
  confirm_red_override?: boolean;
}

export interface HitlJournalEntry {
  commit_id?: string;
  quote_id: string;
  region_id: string;
  scenario?: string;
  plan_sha256: string;
  baseline_sha256?: string;
  idempotency_key?: string;
  risk_tier: HitlRiskTier;
  critical_budget_impact?: boolean;
  slo_411fz_status: Slo411Status;
  delta_cost_mln_rub: number;
  delta_cost_pct: number;
  delta_aviation_flights: number;
  delta_cat1_timely_pre_freeze_pct: number;
  delta_unmet_tons?: number;
  price_of_override_ru?: string;
  excluded_actions?: string[];
  node_caps?: Record<string, Record<string, number>>;
  reason_code?: string | null;
  reason_text?: string | null;
  approved_by?: string | null;
  committed_at_utc?: string;
  fgis_write_back: boolean;
  idempotent_replay?: boolean;
}

export interface HitlCommitResponse {
  committed: boolean;
  idempotent_replay: boolean;
  commit_id: string;
  quote_id: string;
  region_id: string;
  plan_sha256: string;
  risk_tier: HitlRiskTier;
  slo_411fz_status: Slo411Status;
  entry: HitlJournalEntry;
  committed_plan?: ReroutePlan;
  fgis_write_back: boolean;
  provenance?: Provenance;
}

export interface HitlJournalResponse {
  region_id: string;
  entries_count?: number;
  entries: HitlJournalEntry[];
  fgis_write_back: boolean;
  provenance?: Provenance;
}

export interface ParetoPortfolioRequest {
  /** Decision / forecast issue date YYYY-MM-DD (the date selected in the UI). */
  as_of_date?: string | null;
  scenario?: "baseline" | "optimistic";
  water_drop_cm?: number;
  early_warning_days?: number;
  storm_disruption?: boolean;
  allow_lighterage?: boolean;
  allow_winter_road?: boolean;
  excluded_actions?: string[];
  node_caps?: Record<string, Record<string, number>>;
}

export interface ParetoStrategy {
  strategy_id: string;
  label_ru: string;
  hypothesis_ru: string;
  tradeoff_ru: string;
  is_dominated?: boolean;
  is_recommended_default?: boolean;
  slo_411fz_status: Slo411Status;
  plan_sha256: string;
  delta_cost_mln_rub: number;
  delta_cost_pct?: number;
  delta_aviation_flights?: number;
  delta_cat1_timely_pre_freeze_pct?: number;
  delta_unmet_tons?: number;
  summary?: RerouteSummary;
  actions?: RerouteAction[];
  shadow_price_highlights?: ShadowPriceItem[];
  // Optional flat fallbacks if returned directly
  total_cost_mln_rub?: number;
  aviation_flights?: number;
  cat1_timely_pre_freeze_pct?: number;
  cat1_completion_pct?: number;
  lighterage_tons?: number;
  winter_road_tons?: number;
  river_tons?: number;
  aviation_tons?: number;
  unmet_tons?: number;
  plan?: ReroutePlan;
  provenance?: Provenance;
}

export interface ParetoPortfolioResponse {
  region_id: string;
  scenario: string;
  strategies: ParetoStrategy[];
  compute_ms?: number;
  fgis_write_back: boolean;
  provenance?: Provenance;
}

export interface ProvenanceResponse {
  contract_version?: string;
  deployment_mode?: string;
  model_bundle_sha256: string | null;
  metrics_artifact_sha256?: string | null;
  regions_dataset_sha256?: string | null;
  precomputed_sha256?: string | null;
  model_bundle_path?: string | null;
  applicability_boundaries_title_ru?: string;
  applicability_boundaries_ru: string[];
  fgis_write_back?: boolean;
  pdn_152fz_processed?: boolean;
  offline_capable?: boolean;
  offline_mode?: boolean;
  provenance_legend_ru?: Record<string, string>;
  provenance_legend?: Record<string, string>;
}

/**
 * Sentinel-1 SAR shoal properties. The real RTC GeoJSON (data/geo/*_shoals_sar.geojson) ships
 * `corridor_name`, `estimated_shoal_area_km2`, `date_utc`, `concurrent_s2_cloud_pct`,
 * `local_contrast_db`, `detector`; the legacy synthetic fields stay optional for older payloads.
 * Always read through `normalizeSarProps()`.
 */
export interface SarShoalProperties {
  id?: string;
  kind?: string;
  region_id?: string;
  node_id?: string;
  provenance?: string;
  river?: string;
  // Real Sentinel-1 SAR RTC fields
  corridor_id?: string;
  corridor_name?: string;
  scene_id?: string;
  date_utc?: string;
  reference_scene_id?: string;
  reference_date_utc?: string;
  orbit_direction?: string;
  relative_orbit?: number;
  polarization?: string;
  local_contrast_db?: number;
  max_contrast_db?: number;
  vv_mean_db?: number;
  vh_mean_db?: number;
  temporal_vv_delta_db?: number;
  estimated_shoal_area_km2?: number;
  centroid_lon?: number;
  centroid_lat?: number;
  concurrent_s2_cloud_pct?: number;
  detector?: string;
  // Legacy / synthetic fields
  shoal_name_ru?: string;
  sensor?: string;
  method?: string;
  area_km2?: number;
  orbit_date?: string;
  cloud_cover_bypassed_pct?: number;
  depth_risk_cm?: number;
  vv_vh_contrast_db?: number;
  risk_level?: RiskLevel | string;
  summary_ru?: string;
}

export interface NormalizedSarShoal {
  id: string;
  name: string;
  river: string;
  areaKm2: number | null;
  orbitDate: string;
  cloudPct: number | null;
  contrastDb: number | null;
  depthRiskCm: number | null;
  provenance: string;
  sensor: string;
  detector: string;
  sceneId: string | null;
  summary: string | null;
}

function finiteOrNull(v: unknown): number | null {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

const SAR_DETECTOR_RU: Record<string, string> = {
  lee_speckle_2stage_local_contrast_cpu: "Lee-фильтр + 2-этапный локальный контраст (CPU)",
};

/** Maps real and legacy Sentinel-1 SAR property names onto one shape (never empty "SAR  км²"). */
export function normalizeSarProps(raw: Partial<SarShoalProperties> | Record<string, unknown> | undefined | null): NormalizedSarShoal {
  const p = (raw ?? {}) as Record<string, unknown>;
  const detectorRaw = String(p.detector || p.method || "Sentinel-1 SAR RTC");
  return {
    id: String(p.id ?? ""),
    name: String(p.shoal_name_ru || p.corridor_name || "Отмель"),
    river: String(p.river ?? ""),
    areaKm2: finiteOrNull(p.area_km2 ?? p.estimated_shoal_area_km2),
    orbitDate: String(p.orbit_date || p.date_utc || "—"),
    cloudPct: finiteOrNull(p.cloud_cover_bypassed_pct ?? p.concurrent_s2_cloud_pct),
    contrastDb: finiteOrNull(p.local_contrast_db ?? p.vv_vh_contrast_db),
    depthRiskCm: finiteOrNull(p.depth_risk_cm),
    provenance: String(p.provenance || "FACT_SENTINEL1_SAR"),
    sensor: String(p.sensor || (p.polarization ? `Sentinel-1 SAR RTC (${String(p.polarization)})` : "Sentinel-1 SAR RTC (VV/VH)")),
    detector: SAR_DETECTOR_RU[detectorRaw] ?? detectorRaw,
    sceneId: p.scene_id ? String(p.scene_id) : null,
    summary: p.summary_ru ? String(p.summary_ru) : null,
  };
}

/** Area with Russian decimal comma, e.g. "3,79 км²"; "—" when unknown. */
export function fmtSarArea(km2: number | null): string {
  if (km2 === null) return "—";
  return `${km2.toLocaleString("ru-RU", { maximumFractionDigits: km2 < 10 ? 2 : 1 })} км²`;
}

/** Depth risk when known, otherwise the radar contrast. */
export function fmtSarSignal(s: NormalizedSarShoal): string {
  if (s.depthRiskCm !== null) return `Риск осадки: ${Math.round(s.depthRiskCm)} см`;
  if (s.contrastDb !== null) {
    const v = s.contrastDb.toLocaleString("ru-RU", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    return `Контраст: ${s.contrastDb >= 0 ? "+" : "−"}${v.replace("-", "")} дБ`;
  }
  return "Сигнал: —";
}

export interface SarShoalFeature {
  type: "Feature";
  properties: SarShoalProperties;
  geometry: {
    type: "Polygon" | "MultiPolygon" | string;
    coordinates: unknown;
  };
}

export interface SarShoalsGeoJson {
  type: "FeatureCollection";
  name?: string;
  region_id?: string;
  available?: boolean;
  metadata?: Record<string, unknown>;
  features: SarShoalFeature[];
}

export interface DropInRegionResponse {
  region_id: string;
  region_name: string;
  short_name: string;
  is_dynamic: boolean;
  registered: boolean;
  solve_time_ms: number;
  total_time_ms: number;
  region_summary: RegionItem;
  forecast: RegionForecast;
  plan: ReroutePlan;
  message_ru: string;
  provenance: Provenance;
}

export interface DropInDeleteResponse {
  region_id: string;
  removed: boolean;
  remaining_dynamic_regions: string[];
}

export class ApiError extends Error {
  status: number;
  errorCode?: string;

  constructor(message: string, status: number, errorCode?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = errorCode;
  }
}

export function isStorageUnavailableError(err: unknown): boolean {
  if (err instanceof ApiError) {
    if (err.status === 503 || err.errorCode === "storage_unavailable") return true;
  }
  const msg = err instanceof Error ? err.message : String(err ?? "");
  return /503|PostgreSQL|storage_unavailable|OPS_DATABASE_URL/i.test(msg);
}

let cachedOpsStorageReady: boolean | null = null;
let pendingHealthProbe: Promise<boolean | null> | null = null;

export function getCachedOpsStorageReady(): boolean | null {
  return cachedOpsStorageReady;
}

export function setCachedOpsStorageReady(ready: boolean | null): void {
  cachedOpsStorageReady = ready;
}

export async function resolveOpsStorageReady(): Promise<boolean | null> {
  if (cachedOpsStorageReady !== null) return cachedOpsStorageReady;
  if (!pendingHealthProbe) {
    pendingHealthProbe = api
      .health()
      .then((h) => (typeof h.ops_storage_ready === "boolean" ? h.ops_storage_ready : null))
      .catch(() => null)
      .finally(() => {
        pendingHealthProbe = null;
      });
  }
  return pendingHealthProbe;
}

async function parseErrorResponse(r: Response): Promise<{ detail: string; errorCode?: string }> {
  try {
    const body = (await r.json()) as { detail?: unknown; error_code?: unknown };
    const errorCode = typeof body?.error_code === "string" ? body.error_code : undefined;
    if (typeof body?.detail === "string" && body.detail.trim()) {
      return { detail: body.detail.trim(), errorCode };
    }
    if (Array.isArray(body?.detail)) {
      const parts = body.detail
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && typeof item === "object") {
            const obj = item as { loc?: unknown[]; msg?: string };
            const loc = Array.isArray(obj.loc) ? obj.loc.filter((x) => x !== "body").join(".") : "";
            return loc ? `${loc}: ${obj.msg ?? "некорректное значение"}` : (obj.msg ?? "ошибка валидации");
          }
          return "";
        })
        .filter(Boolean);
      if (parts.length > 0) return { detail: parts.slice(0, 4).join("; "), errorCode };
    }
    if (errorCode) return { detail: `HTTP ${r.status}`, errorCode };
  } catch {
    /* ignore */
  }
  return { detail: `HTTP ${r.status}` };
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(url, { signal });
  if (!r.ok) {
    const { detail, errorCode } = await parseErrorResponse(r);
    throw new ApiError(detail, r.status, errorCode);
  }
  return r.json() as Promise<T>;
}

async function postJson<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!r.ok) {
    const { detail, errorCode } = await parseErrorResponse(r);
    throw new ApiError(detail, r.status, errorCode);
  }
  return r.json() as Promise<T>;
}

async function deleteJson<T>(url: string): Promise<T> {
  const r = await fetch(url, { method: "DELETE" });
  if (!r.ok) {
    const { detail, errorCode } = await parseErrorResponse(r);
    throw new ApiError(detail, r.status, errorCode);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: async () => {
    const data = await getJson<HealthResponse>("/api/health");
    if (typeof data.ops_storage_ready === "boolean") {
      cachedOpsStorageReady = data.ops_storage_ready;
    }
    return data;
  },
  regions: (season: SeasonFilter = "all") =>
    getJson<RegionItem[]>(`/api/regions?season=${season}`),
  geo: (rid: string, season: SeasonFilter = "all") =>
    getJson<{ type: string; features?: Array<{ properties?: Record<string, unknown>; geometry?: { type: string; coordinates: unknown } }> }>(
      `/api/regions/${encodeURIComponent(rid)}/geo?season=${season}`
    ),
  forecast: (rid: string, waterDropCm: number, season: SeasonFilter = "all", asOfDate?: string | null) =>
    getJson<RegionForecast>(
      `/api/regions/${rid}/forecast?water_drop_cm=${waterDropCm}&season=${season}${asOfDate ? `&as_of_date=${encodeURIComponent(asOfDate)}` : ""}`
    ),
  forecastScrubber: async (rid: string): Promise<unknown | null> => {
    try {
      const response = await fetch(`/api/regions/${encodeURIComponent(rid)}/forecast-scrubber`);
      if (!response.ok) return null;
      return response.json() as Promise<unknown>;
    } catch {
      return null;
    }
  },
  reroute: (rid: string, req: RerouteRequest, season: SeasonFilter = "all") =>
    postJson<ReroutePlan>(`/api/regions/${rid}/reroute?season=${season}`, req),
  counterfactuals: (rid: string, req: RerouteRequest) =>
    postJson<CounterfactualResponse>(`/api/regions/${rid}/counterfactuals`, req),
  compare2026: (rid: string) =>
    getJson<Compare2026Response>(`/api/regions/${rid}/compare-2026`),
  stressTest: (req: StressTestRequest, signal?: AbortSignal) =>
    postJson<StressTestResponse>("/api/stress-test", req, signal),
  whatIfAgent: (req: WhatIfAgentRequest, signal?: AbortSignal) =>
    postJson<WhatIfAgentResponse>("/api/whatif-agent", req, signal),
  postHitlQuote: (regionId: string, payload: HitlQuoteRequest, signal?: AbortSignal) =>
    postJson<HitlQuoteResponse>(
      `/api/regions/${encodeURIComponent(regionId)}/hitl/quote`,
      payload,
      signal
    ),
  postHitlCommit: (regionId: string, payload: HitlCommitRequest) =>
    postJson<HitlCommitResponse>(
      `/api/regions/${encodeURIComponent(regionId)}/hitl/commit`,
      payload
    ),
  getHitlJournal: (regionId: string) =>
    getJson<HitlJournalResponse>(
      `/api/regions/${encodeURIComponent(regionId)}/hitl/journal`
    ),
  postParetoPortfolio: (regionId: string, payload: ParetoPortfolioRequest, signal?: AbortSignal) =>
    postJson<ParetoPortfolioResponse>(
      `/api/regions/${encodeURIComponent(regionId)}/pareto`,
      payload,
      signal
    ),
  getProvenance: () => getJson<ProvenanceResponse>("/api/provenance"),
  getShoalsSarGeoJson: (regionId: string) =>
    getJson<SarShoalsGeoJson>(
      `/api/regions/${encodeURIComponent(regionId)}/shoals-sar`
    ),
  regionTemplateKolyma: () =>
    getJson<Record<string, unknown>>("/api/regions/template/kolyma_2026"),
  dropInRegion: (payload: Record<string, unknown>) =>
    postJson<DropInRegionResponse>("/api/regions/drop-in", payload),
  removeDropInRegion: (rid: string) =>
    deleteJson<DropInDeleteResponse>(`/api/regions/drop-in/${encodeURIComponent(rid)}`),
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
  optimistic: "Осторожный (14 сут + ДЗЗ)",
};

export const SCENARIO_SHORT_RU: Record<"baseline" | "optimistic", string> = {
  baseline: "Осторожный (14с)",
  optimistic: "Осторожный (14с+ДЗЗ)",
};

export function scenarioLabelForRegion(
  scenario: "baseline" | "optimistic",
  sentinelAvailable?: boolean,
  explicitLabel?: string | null
): string {
  const cleaned = explicitLabel?.trim();
  if (cleaned && !/\b(2\d|[3-9]\d)\s*(сут|дн|день|с\b)/i.test(cleaned)) {
    return cleaned;
  }
  if (scenario === "baseline") return "Осторожный (14 сут)";
  return sentinelAvailable ? "Осторожный (14 сут + ДЗЗ)" : "Осторожный (14 сут)";
}

export function scenarioShortForRegion(
  scenario: "baseline" | "optimistic",
  sentinelAvailable?: boolean
): string {
  if (scenario === "baseline") return "Осторожный (14с)";
  return sentinelAvailable ? "Осторожный (14с+ДЗЗ)" : "Осторожный (14с)";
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
