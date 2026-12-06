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
  /** daily: ML v3 forecast re-issued every day; forecast: the 14-day horizon the plan was solved on. */
  kind: "daily" | "forecast";
  provenance: string;
}

/** Raw /forecast-scrubber payload: one ML v3 forecast issue per calendar day. */
export interface ScrubberDay {
  date: string;
  h: number;
  depth_p50_cm: number;
  depth_p10_cm: number;
  depth_p05_cm: number;
  p_below_std_draft: number;
  p_below_lgt_draft: number;
}
export interface ScrubberNodeIssue {
  disruption_probability: number;
  navigable_window_days: number;
  forecast_min_depth_cm: number;
  depth_provenance: string;
  days: ScrubberDay[];
}
export interface ScrubberSnapshot {
  as_of_date: string;
  overall_disruption_probability: number;
  overall_risk_level: string;
  nodes: Record<string, ScrubberNodeIssue>;
}
export interface ScrubberPayload {
  region_id: string;
  date_from: string;
  date_to: string;
  model_version?: string | null;
  dates: ScrubberSnapshot[];
  provenance?: string;
}

/** What the UI works with: the data window plus the decision date of the current plan. */
export interface ForecastScrubber {
  region_id: string;
  as_of_date: string | null;
  horizon_days: number;
  date_from: string | null;
  date_to: string | null;
  model_version: string | null;
  segments: ScrubberSegment[];
  snapshots: Record<string, ScrubberSnapshot>;
  provenance: string;
}

export const inRange = (date: string, from: string | null, to: string | null) =>
  Boolean(from && to && date >= from && date <= to);

export function buildScrubberView(
  raw: ScrubberPayload | null | undefined,
  forecast: RegionForecast | null | undefined
): ForecastScrubber | undefined {
  if (!raw && !forecast) return undefined;
  const horizon = 14;
  const asOf = forecast?.as_of_date ?? null;
  const snapshots: Record<string, ScrubberSnapshot> = {};
  for (const d of raw?.dates ?? []) snapshots[d.as_of_date] = d;
  const segments: ScrubberSegment[] = [];
  if (raw?.date_from && raw?.date_to) {
    segments.push({ period: "Ежедневные выпуски ML", date_from: raw.date_from, date_to: raw.date_to, kind: "daily", provenance: raw.provenance ?? "MODEL" });
  }
  if (asOf) {
    segments.push({ period: "Горизонт плана", date_from: asOf, date_to: addDays(asOf, horizon), kind: "forecast", provenance: "MODEL" });
  }
  return {
    region_id: raw?.region_id ?? forecast?.region_id ?? "",
    as_of_date: asOf,
    horizon_days: horizon,
    date_from: raw?.date_from ?? null,
    date_to: raw?.date_to ?? null,
    model_version: raw?.model_version ?? null,
    segments,
    snapshots,
    provenance: raw?.provenance ?? "MODEL",
  };
}

/** The segment a date falls on; the plan horizon wins where it overlaps the daily issues. */
export function segmentAt(sc: ForecastScrubber | null | undefined, date: string): ScrubberSegment | null {
  if (!sc) return null;
  const daily = sc.segments.find((s) => s.kind === "daily" && inRange(date, s.date_from, s.date_to)) ?? null;
  if (!daily) return null;
  return sc.segments.find((s) => s.kind === "forecast" && inRange(date, s.date_from, s.date_to)) ?? daily;
}

export interface NodeDateState {
  status: RiskStatus;
  /** p50 depth of the ML v3 issue of that date, next-day lead (Д+1). */
  depthCm: number | null;
  p05Cm: number | null;
  basis: "daily" | null;
  /** Date the forecast was issued on. */
  issuedOn: string | null;
  horizonDay: number | null;
}

const NODATA: NodeDateState = { status: "unknown", depthCm: null, p05Cm: null, basis: null, issuedOn: null, horizonDay: null };

/**
 * Status of a rift on a date, from the ML v3 forecast issued that day (Д+1): critical when even a
 * lighter cannot pass at p50, high when a loaded river vessel cannot, warn when only the p05 tail
 * falls short, ok otherwise. No issue for the date means no status.
 */
export function nodeStateAt(node: ForecastNode, sc: ForecastScrubber | null | undefined, date: string): NodeDateState {
  const issue = sc?.snapshots[date]?.nodes[node.node_id];
  const day = issue?.days.find((d) => d.h === 1) ?? issue?.days[0];
  if (!day || !Number.isFinite(day.depth_p50_cm)) return NODATA;
  const p50 = Math.round(day.depth_p50_cm);
  const p05 = Math.round(day.depth_p05_cm);
  const status: RiskStatus =
    p50 < node.lighterage_draft_cm
      ? "critical"
      : p50 < node.required_loaded_draft_cm
        ? "high"
        : p05 < node.required_loaded_draft_cm
          ? "warn"
          : "ok";
  return { status, depthCm: p50, p05Cm: p05, basis: "daily", issuedOn: date, horizonDay: day.h };
}

/** Calendar span of each observed season period of the forecast timeline. */
export const PERIOD_SPANS: Record<string, [string, string]> = {
  Июн: ["2026-06-01", "2026-06-30"],
  Июл: ["2026-07-01", "2026-07-31"],
  "Авг (1-15)": ["2026-08-01", "2026-08-15"],
  "Авг (16-31)": ["2026-08-16", "2026-08-31"],
  "Сен (1-15)": ["2026-09-01", "2026-09-15"],
};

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
  const idx = periods.findIndex((p) => PERIOD_SPANS[p] && inRange(date, PERIOD_SPANS[p][0], PERIOD_SPANS[p][1]));
  return { seasonIndex: idx >= 0 ? idx : last, horizonDay: 0, noData: false };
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
      source: "ML-прогноз глубин",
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
          `Статус источника: ${hydropostStatusRu(sh.status)}${sh.data_health_score != null ? `, качество данных ${Math.round(sh.data_health_score * 100)}%` : ""}${
            sh.active_source_chain?.length ? `; цепочка: ${sh.active_source_chain.join(" → ")}` : ""
          }.`,
        regionId,
        ...at(n),
        validFrom: asOf,
        validTo: horizonEnd,
        source: "Контроль датчиков",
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
      source: "ML-прогноз глубин",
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
        source: "Оптимизатор HiGHS MILP",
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
        source: "Оптимизатор HiGHS MILP",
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
        source: "Оптимизатор HiGHS MILP",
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
        source: "Оптимизатор HiGHS MILP",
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

export function hydropostStatusRu(status: string | null | undefined): string {
  if (!status) return "Источник не указан";
  if (/SENTINEL|ARCHIVED/i.test(status)) return "Спутник Sentinel-2 / SAR (пост в архиве)";
  if (/ALLRIVERS|LIVE/i.test(status)) return "Гидропост AllRivers + GloFAS";
  if (/FLATLINE/i.test(status)) return "Залипание ряда гидропоста";
  return status;
}

export function solverStatusRu(status: string | null | undefined): string {
  if (!status) return "н/д";
  if (status === "OPTIMAL") return "оптимально";
  if (status === "FEASIBLE_FALLBACK" || status === "FEASIBLE") return "допустимо";
  if (status === "INFEASIBLE_REFUSAL" || status === "INFEASIBLE") return "отказ (нет допустимого плана)";
  return status;
}

export function sloStatusRu(status: string | null | undefined): string {
  if (!status) return "н/д";
  if (status === "PASS") return "Выполнен";
  if (status === "WARN") return "Внимание";
  if (status === "BREACH") return "Нарушен";
  return status;
}

export function humanizeProvenanceNotes(notes: string | null | undefined): string {
  if (!notes) return "";
  return notes
    .replace(/\bFACT_2026\b/g, "Факт 2026")
    .replace(/\bFACT_SENTINEL2_STAC\b/g, "Факт ДЗЗ (Sentinel-2)")
    .replace(/\bFACT_SENTINEL1_SAR\b/g, "Факт ДЗЗ (Sentinel-1 SAR)")
    .replace(/\bASSUMPTION\b/g, "Допущение")
    .replace(/\bMODEL\b/g, "Модель")
    .replace(/docs\/evidence\.md/g, "реестр подтверждённых источников 2026");
}
