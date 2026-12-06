/**
 * 14-day forecast horizon: daily depth trajectory at a limiting rift and the passability of
 * each fleet profile against it.
 *
 * The forecast publishes two anchors per node: the last observed period and the 14-day
 * outlook (p50 / p05 / p02). Days in between are a linear interpolation between those anchors
 * (provenance MODEL); nothing here invents depths outside the published band.
 */

import type { ForecastNode, NodeRiskProfile } from "../api/client";

export const HORIZON_DAYS = 14;

export interface DepthBand {
  p50: number;
  p05: number;
  p02: number;
}

const clampDay = (day: number) => Math.max(0, Math.min(HORIZON_DAYS, Math.round(day)));

/** Depth band at the rift on horizon day `day` (0 = last observation, 14 = outlook). */
export function depthAt(node: ForecastNode, day: number, shiftCm = 0): DepthBand {
  const tl = node.timeline;
  const end = tl[tl.length - 1];
  const start = tl.length > 1 ? tl[tl.length - 2] : undefined;
  const endP50 = end?.depth_p50_cm ?? end?.depth_cm ?? node.forecast_min_depth_cm;
  const endP05 = end?.depth_p05_cm ?? node.forecast_depth_p05_cm ?? node.depth_p05_cm ?? endP50;
  const endP02 = end?.depth_p02_cm ?? node.forecast_depth_p02_cm ?? node.depth_p02_cm ?? endP05;
  const startP50 = start?.depth_p50_cm ?? start?.depth_cm ?? endP50;
  // The last observation carries no spread of its own: the band opens up over the horizon
  const startP05 = start?.depth_p05_cm ?? startP50 - (endP50 - endP05) * 0.25;
  const startP02 = start?.depth_p02_cm ?? startP50 - (endP50 - endP02) * 0.25;
  const f = clampDay(day) / HORIZON_DAYS;
  const lerp = (a: number, b: number) => Math.round(a + (b - a) * f + shiftCm);
  return { p50: lerp(startP50, endP50), p05: lerp(startP05, endP05), p02: lerp(startP02, endP02) };
}

/**
 * Depth band on horizon day `day` from the model's own daily quantiles where the API publishes
 * them (ML v3 `days`), falling back to the anchor interpolation of {@link depthAt}.
 */
export function dailyBand(node: ForecastNode, day: number, shiftCm = 0): DepthBand {
  const real = node.days?.find((x) => x.h === clampDay(day));
  if (!real || !Number.isFinite(real.depth_p50_cm)) return depthAt(node, day, shiftCm);
  const r = (v: number | undefined | null, fb: number) => Math.round((Number.isFinite(v as number) ? (v as number) : fb) + shiftCm);
  const p50 = r(real.depth_p50_cm, 0);
  const p05 = r(real.depth_p05_cm, p50 - shiftCm);
  return { p50, p05, p02: r(real.depth_p02_cm, p05 - shiftCm) };
}

export function horizonDate(asOf: string | null | undefined, day: number): Date | null {
  if (!asOf) return null;
  const d = new Date(`${asOf}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return null;
  d.setUTCDate(d.getUTCDate() + clampDay(day));
  return d;
}

export function fmtDayMonth(d: Date | null): string {
  if (!d) return "—";
  return `${String(d.getUTCDate()).padStart(2, "0")}.${String(d.getUTCMonth() + 1).padStart(2, "0")}`;
}

export type PassStatus = "ok" | "risk" | "stop";
export const PASS_LABEL_RU: Record<PassStatus, string> = { ok: "Норма", risk: "Риск", stop: "Стоп" };

export interface FleetProfile {
  id: "river_loaded" | "river_half" | "river_return" | "lighter";
  label: string;
  /** Required depth incl. the 15 cm under-keel clearance. */
  requiredCm: number;
  /** Which forecast quantile the profile is checked against. */
  basis: "p50" | "p05";
}

const UKC_CM = 15;

/** The four profiles of the matrix, with drafts taken from the optimiser's own risk profile. */
export function fleetProfiles(node: ForecastNode, risk?: NodeRiskProfile | null): FleetProfile[] {
  const loaded = risk?.std_loaded_req_cm ?? node.required_loaded_draft_cm;
  const empty = risk?.std_empty_req_cm ?? Math.round(loaded * 0.48);
  const lighter = risk?.lgt_loaded_req_cm ?? node.lighterage_draft_cm;
  return [
    { id: "river_loaded", label: "Судно с грузом", requiredCm: loaded, basis: "p50" },
    { id: "river_half", label: "Судно, загрузка 50%", requiredCm: Math.round((loaded + empty) / 2), basis: "p50" },
    { id: "river_return", label: "Порожний возврат", requiredCm: empty, basis: "p05" },
    { id: "lighter", label: "Мелкосидящая баржа", requiredCm: lighter, basis: "p50" },
  ];
}

/**
 * Outbound profiles: stop when even p50 is short of the draft, risk when only the p05 tail is.
 * The empty return is planned on p05 itself, so its risk tail is p02.
 */
export function passStatus(profile: FleetProfile, band: DepthBand): PassStatus {
  const [basis, tail] = profile.basis === "p50" ? [band.p50, band.p05] : [band.p05, band.p02];
  if (basis < profile.requiredCm) return "stop";
  if (tail < profile.requiredCm) return "risk";
  return "ok";
}

/** Rift status on the map: critical when even a lighter cannot pass, attention when a loaded vessel cannot. */
export type RiftStatus = "norm" | "attention" | "critical";

export function riftStatus(node: ForecastNode, depthCm: number): RiftStatus {
  if (depthCm < node.lighterage_draft_cm) return "critical";
  if (depthCm < node.required_loaded_draft_cm) return "attention";
  return "norm";
}

export { UKC_CM };
