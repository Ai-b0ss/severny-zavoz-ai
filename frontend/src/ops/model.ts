/**
 * Ops HQ domain model: risk semantics, the calendar of real data per region, node state on a
 * date, alerts derived from API payloads and the locally persisted journal.
 *
 * Nothing here invents numbers: every value is read from an API payload, and a date outside a
 * region's data window resolves to the "unknown" status ("н/д"), never to "ok".
 */
import type {
  ForecastNode,
  RegionForecast,
  RegionItem,
  ReroutePlan,
  RiskLevel,
} from "../api/client";
import { depthAt } from "../utils/horizon";

/* ------------------------------------------------------------------ risk */

export type RiskStatus = "ok" | "warn" | "high" | "critical" | "unknown";

export const RISK_ORDER: RiskStatus[] = ["critical", "high", "warn", "ok", "unknown"];

export const RISK_META: Record<RiskStatus, { label: string; short: string; color: string }> = {
  ok: { label: "Штатно", short: "Штатно", color: "var(--risk-ok)" },
  warn: { label: "Прогнозируется проблема", short: "Внимание", color: "var(--risk-warn)" },
  high: { label: "Высокий риск срыва", short: "Высокий", color: "var(--risk-high)" },
  critical: { label: "Критическая ситуация", short: "Критично", color: "var(--risk-critical)" },
  unknown: { label: "Нет данных", short: "н/д", color: "var(--risk-unknown)" },
};

export function riskFromLevel(level: RiskLevel | null | undefined): RiskStatus {
  if (level === "CRITICAL") return "critical";
  if (level === "HIGH") return "high";
  if (level === "MEDIUM") return "warn";
  if (level === "LOW") return "ok";
  return "unknown";
}

const SEVERITY_RANK: Record<RiskStatus, number> = { critical: 4, high: 3, warn: 2, ok: 1, unknown: 0 };
export const worstRisk = (list: RiskStatus[]): RiskStatus =>
  list.reduce<RiskStatus>((acc, s) => (SEVERITY_RANK[s] > SEVERITY_RANK[acc] ? s : acc), list.length ? "ok" : "unknown");
export const riskRank = (s: RiskStatus) => SEVERITY_RANK[s];

/* ------------------------------------------------------------------ rivers */

export type RiverKey = "yana" | "lower-tunguska" | "indigirka";
export type RiverFilter = RiverKey | "all";

export interface RiverSpec {
  key: RiverKey;
  label: string;
  /** Exact `river` value used by the forecast nodes and the region catalog. */
  river: string;
  regionId: string;
  /** Camera frame for the fly-to (bounds of the surveyed channel / the demo corridor). */
  bounds: [[number, number], [number, number]];
}

export const RIVERS: RiverSpec[] = [
  { key: "yana", label: "Яна", river: "Яна", regionId: "yakutia_2026", bounds: [[133.0, 67.4], [136.9, 71.6]] },
  {
    key: "lower-tunguska",
    label: "Нижняя Тунгуска",
    river: "Нижняя Тунгуска",
    regionId: "evenkia_2026",
    bounds: [[98.6, 62.95], [105.5, 64.75]],
  },
  { key: "indigirka", label: "Индигирка", river: "Индигирка", regionId: "yakutia_2026", bounds: [[141.8, 66.6], [150.8, 71.5]] },
];

export const riverByKey = (k: string | null | undefined): RiverSpec | undefined => RIVERS.find((r) => r.key === k);
export const riverByName = (name: string): RiverSpec | undefined => RIVERS.find((r) => r.river === name);
export const RIVER_REGION_IDS = Array.from(new Set(RIVERS.map((r) => r.regionId)));

/** Region ids a river filter covers. */
export function regionIdsFor(filter: RiverFilter): string[] {
  if (filter === "all") return RIVER_REGION_IDS;
  const spec = riverByKey(filter);
  return spec ? [spec.regionId] : RIVER_REGION_IDS;
}

export const nodeMatchesFilter = (river: string, filter: RiverFilter) =>
  filter === "all" ? Boolean(riverByName(river)) : riverByKey(filter)?.river === river;

/* ------------------------------------------------------------------ dates */

export const YEAR = 2026;
export const YEAR_START = `${YEAR}-01-01`;
export const YEAR_END = `${YEAR}-12-31`;

export function parseIso(iso: string): number {
  return Date.UTC(Number(iso.slice(0, 4)), Number(iso.slice(5, 7)) - 1, Number(iso.slice(8, 10)));
}
export function toIso(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10);
}
export const addDays = (iso: string, d: number) => toIso(parseIso(iso) + d * 86_400_000);
export const diffDays = (from: string, to: string) => Math.round((parseIso(to) - parseIso(from)) / 86_400_000);
export const isIsoDate = (v: string | null | undefined): v is string =>
  Boolean(v && /^\d{4}-\d{2}-\d{2}$/.test(v) && !Number.isNaN(parseIso(v)));

const MONTHS_GEN = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"];
export function fmtDate(iso: string | null | undefined): string {
  if (!isIsoDate(iso)) return "н/д";
  return `${iso.slice(8, 10)}.${iso.slice(5, 7)}.${iso.slice(0, 4)}`;
}
export function fmtDateShort(iso: string | null | undefined): string {
  if (!isIsoDate(iso)) return "н/д";
  return `${iso.slice(8, 10)}.${iso.slice(5, 7)}`;
}
export function fmtDateLong(iso: string | null | undefined): string {
  if (!isIsoDate(iso)) return "н/д";
  return `${Number(iso.slice(8, 10))} ${MONTHS_GEN[Number(iso.slice(5, 7)) - 1]} ${iso.slice(0, 4)}`;
}
export function fmtDateTime(isoTs: string | null | undefined): string {
  if (!isoTs) return "н/д";
  const d = new Date(isoTs);
  if (Number.isNaN(d.getTime())) return "н/д";
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getDate())}.${p(d.getMonth() + 1)}.${d.getFullYear()} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

/* ------------------------------------------------------------------ data window */

export interface ScrubberSegment {
  period: string;
  date_from: string;
  date_to: string;
  kind: "observed" | "forecast";
  provenance: string;
}

export interface ForecastScrubber {
  region_id: string;
  year: number;
  as_of_date: string | null;
  horizon_days: number;
  date_from: string | null;
  date_to: string | null;
  segments: ScrubberSegment[];
  note_ru: string;
  provenance: string;
}

export const inRange = (date: string, from: string | null, to: string | null) =>
  Boolean(from && to && date >= from && date <= to);

/** The segment a date falls on; the forecast window wins where it overlaps an observed period. */
export function segmentAt(sc: ForecastScrubber | null | undefined, date: string): ScrubberSegment | null {
  if (!sc) return null;
  const fc = sc.segments.find((s) => s.kind === "forecast" && inRange(date, s.date_from, s.date_to));
  if (fc) return fc;
  return sc.segments.find((s) => s.kind === "observed" && inRange(date, s.date_from, s.date_to)) ?? null;
}

export interface NodeDateState {
  status: RiskStatus;
  /** Depth used for the status (p50 on the forecast horizon, period median otherwise). */
  depthCm: number | null;
  p05Cm: number | null;
  basis: "observed" | "forecast" | null;
  period: string | null;
  horizonDay: number | null;
}

const NODATA: NodeDateState = { status: "unknown", depthCm: null, p05Cm: null, basis: null, period: null, horizonDay: null };

/**
 * Status of a rift on a date: critical when even a lighter cannot pass, high when a loaded river
 * vessel cannot, warn when only the p05 tail of the forecast falls short, ok otherwise.
 */
export function nodeStateAt(node: ForecastNode, sc: ForecastScrubber | null | undefined, date: string): NodeDateState {
  const seg = segmentAt(sc, date);
  if (!seg || !sc) return NODATA;
  if (seg.kind === "forecast" && sc.as_of_date) {
    const day = diffDays(sc.as_of_date, date);
    const band = depthAt(node, day);
    const status: RiskStatus =
      band.p50 < node.lighterage_draft_cm
        ? "critical"
        : band.p50 < node.required_loaded_draft_cm
          ? "high"
          : band.p05 < node.required_loaded_draft_cm
            ? "warn"
            : "ok";
    return { status, depthCm: band.p50, p05Cm: band.p05, basis: "forecast", period: seg.period, horizonDay: day };
  }
  const point = node.timeline.find((t) => t.period === seg.period);
  if (!point || !Number.isFinite(point.depth_cm)) return NODATA;
  const depth = Math.round(point.depth_cm);
  const status: RiskStatus =
    depth < node.lighterage_draft_cm ? "critical" : depth < node.required_loaded_draft_cm ? "high" : "ok";
  return { status, depthCm: depth, p05Cm: null, basis: "observed", period: seg.period, horizonDay: null };
}

/** Map controls (season period index + horizon day) for a date; `noData` outside the window. */
export function mapParamsAt(
  forecast: RegionForecast | null | undefined,
  sc: ForecastScrubber | null | undefined,
  date: string
): { seasonIndex: number; horizonDay: number; noData: boolean } {
  const periods = forecast?.nodes[0]?.timeline.map((t) => t.period) ?? [];
  const last = Math.max(0, periods.length - 1);
  const seg = segmentAt(sc, date);
  if (!seg || !periods.length) return { seasonIndex: last, horizonDay: 0, noData: true };
  if (seg.kind === "forecast" && sc?.as_of_date) {
    return { seasonIndex: last, horizonDay: Math.max(0, Math.min(14, diffDays(sc.as_of_date, date))), noData: false };
  }
  const idx = periods.indexOf(seg.period);
  return idx >= 0 ? { seasonIndex: idx, horizonDay: 0, noData: false } : { seasonIndex: last, horizonDay: 0, noData: true };
}

/* ------------------------------------------------------------------ alerts */

export type AlertKind = "forecast" | "logistics" | "technical";
export const ALERT_KIND_RU: Record<AlertKind, string> = {
  forecast: "Прогнозный",
  logistics: "Логистический",
  technical: "Технический",
};

export type AlertLifecycle = "detected" | "reviewed" | "decided" | "resolved";
export const ALERT_LIFECYCLE: AlertLifecycle[] = ["detected", "reviewed", "decided", "resolved"];
export const ALERT_LIFECYCLE_RU: Record<AlertLifecycle, string> = {
  detected: "Обнаружен",
  reviewed: "Рассмотрен",
  decided: "Решение принято",
  resolved: "Устранён",
};

export interface OpsAlert {
  id: string;
  kind: AlertKind;
  severity: Exclude<RiskStatus, "ok" | "unknown">;
  title: string;
  detail: string;
  regionId: string;
  river: string | null;
  nodeId: string | null;
  nodeName: string | null;
  lon: number | null;
  lat: number | null;
  validFrom: string | null;
  validTo: string | null;
  source: string;
  provenance: string;
}

const short = (name: string) => name.split("(")[0].split("/")[0].trim();

export function deriveAlerts(
  regionId: string,
  forecast: RegionForecast | null | undefined,
  sc: ForecastScrubber | null | undefined,
  plan: ReroutePlan | null | undefined
): OpsAlert[] {
  const out: OpsAlert[] = [];
  if (!forecast) return out;
  const asOf = sc?.as_of_date ?? forecast.as_of_date ?? null;
  const horizonEnd = asOf ? addDays(asOf, sc?.horizon_days ?? 14) : null;
  const nodes = forecast.nodes;
  const top = [...nodes].sort((a, b) => b.disruption_probability - a.disruption_probability)[0] ?? null;
  const at = (n: ForecastNode | null) => ({
    river: n?.river ?? null,
    nodeId: n?.node_id ?? null,
    nodeName: n ? short(n.node_name) : null,
    lon: n?.lon ?? null,
    lat: n?.lat ?? null,
  });

  for (const n of nodes) {
    const sev = riskFromLevel(n.risk_level);
    if (sev === "ok" || sev === "unknown") continue;
    out.push({
      id: `fc:${n.node_id}:${asOf ?? "na"}`,
      kind: "forecast",
      severity: sev,
      title: `Риск срыва навигации ${Math.round(n.disruption_probability * 100)}% — ${short(n.node_name)}`,
      detail: `${n.limiting_shoal}: прогноз мин. глубины ${n.forecast_min_depth_cm} см при проходной осадке в грузу ${n.required_loaded_draft_cm} см (лихтер ${n.lighterage_draft_cm} см), горизонт 14 сут от ${fmtDate(asOf)}.`,
      regionId,
      ...at(n),
      validFrom: asOf,
      validTo: horizonEnd,
      source: "ML-прогноз /forecast",
      provenance: n.provenance,
    });
    const sh = n.sensor_health;
    if (sh && (sh.flatline_detected || /ARCHIVED/i.test(sh.status) || (sh.data_health_score != null && sh.data_health_score < 0.7))) {
      out.push({
        id: `tech:${n.node_id}:${sh.status}`,
        kind: "technical",
        severity: "warn",
        title: `Датчик: ${sh.flatline_detected ? "залипание ряда" : /ARCHIVED/i.test(sh.status) ? "гидропост в архиве" : "низкое качество данных"} — ${short(n.node_name)}`,
        detail:
          sh.summary_ru ??
          `Статус источника ${sh.status}${sh.data_health_score != null ? `, качество данных ${Math.round(sh.data_health_score * 100)}%` : ""}${
            sh.active_source_chain?.length ? `; цепочка: ${sh.active_source_chain.join(" → ")}` : ""
          }.`,
        regionId,
        ...at(n),
        validFrom: asOf,
        validTo: horizonEnd,
        source: "sensor_health",
        provenance: "MODEL",
      });
    }
  }

  if (forecast.first_alert_date) {
    out.push({
      id: `fc-signal:${regionId}:${forecast.first_alert_date}`,
      kind: "forecast",
      severity: "high",
      title: `Первый устойчивый ML-сигнал P≥${forecast.alert_threshold ?? 0.45} — ${forecast.region_name.split("—")[0].trim()}`,
      detail: forecast.lead_warning_note_ru ?? `ML-модель выдала сигнал ${fmtDate(forecast.first_alert_date)}.`,
      regionId,
      ...at(top),
      validFrom: forecast.first_alert_date,
      validTo: horizonEnd,
      source: "ML-прогноз /forecast",
      provenance: "MODEL",
    });
  }
  if (forecast.disruption_date) {
    out.push({
      id: `event:${regionId}:${forecast.disruption_date}`,
      kind: "forecast",
      severity: "critical",
      title: forecast.disruption_label_ru ?? "Срыв навигации",
      detail: `Зафиксированное событие сезона 2026 (${fmtDate(forecast.disruption_date)}) в бассейне «${forecast.region_name}».`,
      regionId,
      ...at(top),
      validFrom: forecast.disruption_date,
      validTo: horizonEnd,
      source: "Хронология сезона 2026",
      provenance: forecast.fact_dates_provenance ?? "FACT_2026",
    });
  }

  if (plan) {
    for (const r of plan.rejected_measures ?? []) {
      if (r.reason_code === "DISABLED_BY_REQUEST") continue;
      const node = nodes.find((n) => n.node_id === r.node_id) ?? null;
      out.push({
        id: `rej:${r.node_id}:${r.measure_type}:${r.reason_code}`,
        kind: "logistics",
        severity: r.reason_code === "CAPACITY_EXHAUSTED" ? "warn" : "high",
        title: `Солвер отклонил меру — ${short(r.node_name)}`,
        detail: r.reason_ru,
        regionId,
        ...at(node),
        validFrom: asOf,
        validTo: horizonEnd,
        source: "HiGHS MILP /reroute",
        provenance: r.provenance,
      });
    }
    const unmet = plan.summary.unmet_tons ?? 0;
    if (unmet > 0.5) {
      out.push({
        id: `unmet:${regionId}:${plan.plan_sha256 ?? "na"}`,
        kind: "logistics",
        severity: "critical",
        title: `Недовоз ${Math.round(unmet).toLocaleString("ru-RU")} т в плане системы`,
        detail: "Оптимизатор не смог закрыть весь спрос в допустимых мерах — нужны дополнительные меры или бюджет.",
        regionId,
        ...at(top),
        validFrom: asOf,
        validTo: horizonEnd,
        source: "HiGHS MILP /reroute",
        provenance: "MODEL",
      });
    }
    const diag = plan.solver_diagnostics;
    if (diag && diag.status === "INFEASIBLE_REFUSAL") {
      out.push({
        id: `infeasible:${regionId}`,
        kind: "logistics",
        severity: "critical",
        title: "Солвер: допустимого плана нет",
        detail: "HiGHS MILP вернул отказ — ограничения несовместны.",
        regionId,
        ...at(top),
        validFrom: asOf,
        validTo: horizonEnd,
        source: "HiGHS MILP /reroute",
        provenance: "MODEL",
      });
    }
    for (const b of diag?.mandate_guard_breaches ?? []) {
      out.push({
        id: `guard:${regionId}:${b}`,
        kind: "logistics",
        severity: "critical",
        title: "Нарушение мандата 411-ФЗ",
        detail: b,
        regionId,
        ...at(top),
        validFrom: asOf,
        validTo: horizonEnd,
        source: "HiGHS MILP /reroute",
        provenance: "MODEL",
      });
    }
  }
  return out;
}

export const alertActiveOn = (a: OpsAlert, date: string) =>
  Boolean(a.validFrom && date >= a.validFrom && (!a.validTo || date <= a.validTo));

/* ------------------------------------------------------------------ local persistence */

export interface AlertStateEntry {
  status: AlertLifecycle;
  history: Array<{ at: string; status: AlertLifecycle; note?: string }>;
}
export type AlertStateMap = Record<string, AlertStateEntry>;

export type JournalKind = "decision" | "alert" | "run";
export const JOURNAL_KIND_RU: Record<JournalKind, string> = {
  decision: "Решение диспетчера",
  alert: "Алерт",
  run: "Запуск расчёта",
};

export interface LocalJournalEntry {
  id: string;
  at: string;
  kind: JournalKind;
  regionId: string;
  title: string;
  detail: string;
  source: "local";
}

const ALERTS_KEY = "sz-ops-alert-states-v1";
const JOURNAL_KEY = "sz-ops-journal-v1";

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}
function writeJson(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage full / disabled: the in-memory state still works */
  }
}

export const loadAlertStates = () => readJson<AlertStateMap>(ALERTS_KEY, {});
export const saveAlertStates = (m: AlertStateMap) => writeJson(ALERTS_KEY, m);
export const loadJournal = () => readJson<LocalJournalEntry[]>(JOURNAL_KEY, []);
export const saveJournal = (j: LocalJournalEntry[]) => writeJson(JOURNAL_KEY, j.slice(-500));

export const newId = () =>
  typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `id-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

/* ------------------------------------------------------------------ URL state */

export type View = "geo" | "hq";
export type HqTab = "overview" | "alerts" | "forecast" | "optimization" | "monitoring" | "retro" | "journal";
export const HQ_TABS: HqTab[] = ["overview", "alerts", "forecast", "optimization", "monitoring", "retro", "journal"];

export interface UrlState {
  view: View;
  tab: HqTab;
  region: RiverFilter;
  date: string | null;
}

export function readUrlState(): UrlState {
  const q = new URLSearchParams(window.location.search);
  const view = q.get("view") === "hq" ? "hq" : "geo";
  const tabRaw = q.get("tab") as HqTab | null;
  const regionRaw = q.get("region");
  const dateRaw = q.get("date");
  return {
    view,
    tab: tabRaw && HQ_TABS.includes(tabRaw) ? tabRaw : "overview",
    region: regionRaw && riverByKey(regionRaw) ? (regionRaw as RiverKey) : regionRaw === "all" ? "all" : "yana",
    date: isIsoDate(dateRaw) && dateRaw.startsWith(String(YEAR)) ? dateRaw : null,
  };
}

export function writeUrlState(s: UrlState) {
  const q = new URLSearchParams(window.location.search);
  q.set("view", s.view);
  q.set("tab", s.tab);
  q.set("region", s.region);
  if (s.date) q.set("date", s.date);
  else q.delete("date");
  const next = `${window.location.pathname}?${q.toString()}${window.location.hash}`;
  if (next !== `${window.location.pathname}${window.location.search}${window.location.hash}`) {
    window.history.replaceState(null, "", next);
  }
}

/* ------------------------------------------------------------------ helpers */

export const regionShort = (r: RegionItem | undefined, fallback: string) =>
  r ? r.short_name.split("(")[0].trim() : fallback;

export const fmtNum = (n: number | null | undefined, digits = 0): string =>
  n == null || !Number.isFinite(n)
    ? "н/д"
    : new Intl.NumberFormat("ru-RU", { maximumFractionDigits: digits, minimumFractionDigits: 0 }).format(n);

export const fmtPct = (n: number | null | undefined, digits = 1) => (n == null || !Number.isFinite(n) ? "н/д" : `${fmtNum(n, digits)}%`);
