/**
 * Human captions for backend codes. The open UI never shows a raw provenance / source constant:
 * every code goes through these tables, and the technical code survives only in tooltips.
 */

/** Short provenance caption (badge / dot label). */
export const PROV_RU: Record<string, string> = {
  FACT_2026: "Факт 2026",
  FACT_2026_CARRIED: "Факт 2026",
  FACT_SENTINEL2_STAC: "Факт ДЗЗ",
  FACT_SENTINEL1_SAR: "Факт ДЗЗ",
  MODEL: "Модель",
  ASSUMPTION: "Допущение",
  CLIMATOLOGY: "Климатическая норма",
};

/** One-line explanation of a provenance, for the tooltip. */
export const PROV_HINT: Record<string, string> = {
  FACT_2026: "Факт навигации 2026: бюллетени и отчёты о завозе",
  FACT_2026_CARRIED: "Факт навигации 2026: последний замер, перенесённый на дату",
  FACT_SENTINEL2_STAC: "Факт: спутниковые снимки Sentinel-2",
  FACT_SENTINEL1_SAR: "Факт: радарные снимки Sentinel-1",
  MODEL: "Расчёт модели: ML-прогноз или оптимизатор",
  ASSUMPTION: "Допущение: оценка там, где прямых данных нет",
  CLIMATOLOGY: "Климатическая норма по многолетним данным",
};

/** Data source / hydropost status of a forecast node. */
export const SOURCE_RU: Record<string, string> = {
  LIVE_ALLRIVERS: "Гидропосты (открытые данные)",
  LIVE_HYDROPOST: "Гидропост (открытые данные)",
  LIVE_HYDROPOST_ALLRIVERS: "Гидропосты (открытые данные)",
  ARCHIVED_USE_SENTINEL_AND_OPENMETEO: "Архив гидропоста, спутник и метеоданные",
};

/** Provenance tone for the quiet dot: fact / model / assumption. */
export function provTone(p: string | null | undefined): "fact" | "model" | "assumption" {
  if (!p) return "model";
  if (p.startsWith("FACT")) return "fact";
  if (p === "ASSUMPTION" || p === "CLIMATOLOGY") return "assumption";
  return "model";
}

export const provLabel = (p: string | null | undefined): string => (p ? PROV_RU[p] ?? SOURCE_RU[p] ?? "Модель" : "");
export const provHint = (p: string | null | undefined): string => (p ? PROV_HINT[p] ?? provLabel(p) : "");
export const sourceLabel = (code: string | null | undefined): string => (code ? SOURCE_RU[code] ?? PROV_RU[code] ?? code : "");

const MONTHS_SHORT = ["янв", "фев", "мар", "апр", "мая", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"];

/** «28 сен» from an ISO date (YYYY-MM-DD…); falls back to the input when it does not parse. */
export function dayMonthRu(iso: string | null | undefined): string {
  if (!iso) return "—";
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso);
  if (!m) return iso;
  return `${Number(m[3])} ${MONTHS_SHORT[Number(m[2]) - 1]}`;
}

/** Freeze-up method codes of the ice model. */
export function freezeMethodRu(code: string | null | undefined): string {
  if (!code) return "";
  if (/^FDD/i.test(code)) return "Расчёт по накопленному морозу (с сентября)";
  return "Климатический расчёт";
}

const CODE_RE = /\b(FACT_2026_CARRIED|FACT_2026|FACT_SENTINEL2_STAC|FACT_SENTINEL1_SAR|ASSUMPTION|CLIMATOLOGY|MODEL|LIVE_HYDROPOST_ALLRIVERS|LIVE_HYDROPOST|LIVE_ALLRIVERS|ARCHIVED_USE_SENTINEL_AND_OPENMETEO)\b/g;

const PROV_CODES = "FACT_2026_CARRIED|FACT_2026|FACT_SENTINEL2_STAC|FACT_SENTINEL1_SAR|ASSUMPTION|CLIMATOLOGY|MODEL";
const PROV_ONLY_BRACKETED = new RegExp(`\\s*[([]\\s*(${PROV_CODES})\\s*[)\\]]`, "g");
const PROV_ONLY_INLINE = new RegExp(`\\s*[·:—-]?\\s*\\b(${PROV_CODES})\\b:?`, "g");

/** Replaces backend source codes inside a free-text note with Russian captions and drops origin marks. */
export function humanizeCodes(text: string | null | undefined): string {
  if (!text) return "";
  return text
    // Origin marks (fact / model / assumption) are technical: dropped from the text with their brackets
    .replace(PROV_ONLY_BRACKETED, "")
    .replace(PROV_ONLY_INLINE, "")
    .replace(CODE_RE, (code) => SOURCE_RU[code] ?? PROV_RU[code] ?? code)
    .replace(/\s{2,}/g, " ")
    .replace(/\s+([,.;:)])/g, "$1")
    .trim()
    // Server notes sometimes chain steps with arrow glyphs; the interface never shows them
    .replace(/\s*[\u2190-\u21FF\u27F0-\u27FF\u2900-\u297F]\s*/g, " — ");
}

const FLEET_RU: Record<string, string> = {
  RIVER_STANDARD: "речной флот",
  LIGHTERAGE_BARGE: "перевалка на баржи",
  LIGHTERAGE: "перевалка на баржи",
  WINTER_ROAD: "автозимник",
  AVIATION_AN26: "авиадоставка",
  AVIATION_LAST_RESORT: "авиадоставка",
  PARTIAL_LOAD: "частичная загрузка",
  ACCELERATE_RIVER: "ускоренный рейс",
  REALLOCATE_VESSEL: "перераспределение судна",
  DEFERRED: "перенос срока",
  UNMET_DEMAND: "недовоз",
};
const FLEET_RE = new RegExp(`\\b(${Object.keys(FLEET_RU).join("|")})\\b`, "g");

/**
 * Server plan text in plain Russian: transport codes become words, «18000.0 т» becomes «18 000 т»,
 * ISO dates become «25 янв 2027».
 */
export function humanizePlanText(text: string | null | undefined): string {
  if (!text) return "";
  return humanizeCodes(text)
    // Solver internals (LP shadow prices, compute times) are not for the dispatcher
    .replace(/\s*Опорная теневая цена[\s\S]*$/, "")
    .replace(/\s*(?:по предельному маршруту\s+)?HiGHS(?:\s+(?:MILP|LP))?/g, "")
    .replace(/\bMILP\b|\bLP\b/g, "")
    .replace(/\s*\(?(?:расч[её]т[^()]*?)?\d[\d.,]*\s*мс(?![а-яё])\)?/g, "")
    .replace(FLEET_RE, (c) => FLEET_RU[c] ?? c)
    .replace(/(\d{4})-(\d{2})-(\d{2})/g, (_, y: string, m: string, d: string) => `${Number(d)} ${MONTHS_SHORT[Number(m) - 1]} ${y}`)
    .replace(/(\d[\d ]*)\.(\d+)(?=\s*(т|млн|см|%))/g, (_, int: string, frac: string) => {
      const n = Number(`${int.replace(/\s/g, "")}.${frac}`);
      return n.toLocaleString("ru-RU", { maximumFractionDigits: n >= 100 ? 0 : 1 });
    })
    .replace(/\b(\d{4,})(?=\s*т\b)/g, (n: string) => Number(n).toLocaleString("ru-RU"))
    .replace(/\s{2,}/g, " ")
    .trim();
}

const JOB_RU: Record<string, string> = {
  optimization: "расчёт плана перевозок",
  forecast_inference: "обновление прогноза глубин",
  model_training: "переобучение модели прогноза",
};
const JOB_DONE_RU: Record<string, string> = {
  optimization: "Расчёт плана перевозок выполнен",
  forecast_inference: "Прогноз глубин обновлён",
  model_training: "Модель прогноза переобучена",
};
const OBJECTIVE_RU: Record<string, string> = {
  max_delivery: "максимум доставки",
  min_cost: "минимум стоимости",
  min_risk: "минимум риска",
  balanced: "сбалансированное решение",
};
const ALERT_STATUS_RU: Record<string, string> = {
  detected: "обнаружена",
  reviewed: "рассмотрена",
  decision_made: "решение принято",
  resolved: "устранена",
};

/** Server audit summaries carry ids and internal names (LATCH, job ids, plan ids): the dispatcher sees plain words. */
export function humanizeAuditText(text: string | null | undefined): string {
  if (!text) return "";
  return humanizeCodes(text)
    .replace(/^Коммит LATCH\s+\S+\s*\([^)]*\):\s*/, "Решение записано. ")
    .replace(/^Котировка LATCH\s+\S+:\s*/, "")
    .replace(/^Рекомендация\s+\S+:\s*принят совместный план\s+\S+\s+через LATCH\s*\(\S+\)/, "Принят совместный план перевозок")
    .replace(/^Рекомендация\s+\S+:\s*/, "Рекомендация ")
    .replace(/^Сохранён план\s+\S+\s+\(цель\s+(\w+)\)\s+на\s+/, (_, g: string) => `Сохранён план перевозок (${OBJECTIVE_RU[g] ?? "выбранная цель"}) на `)
    .replace(/^Поставлена задача\s+(\w+)\s+\(\S+\)/, (_, k: string) => `Запущено ${JOB_RU[k] ?? "задание"}`)
    .replace(/^Задача\s+(\w+)\s+\(\S+\)\s+выполнена за\s+[\d.,]+\s*мс/, (_, k: string) => JOB_DONE_RU[k] ?? "Задание выполнено")
    .replace(/^Задача\s+(\w+)\s+\(\S+\)\s+завершилась ошибкой:.*$/, (_, k: string) => `Не удалось выполнить ${JOB_RU[k] ?? "задание"}`)
    .replace(/^Задача\s+\S+\s+прервана перезапуском/, "Задание прервано перезапуском сервера")
    .replace(/^Опубликована модель\s+\S+\s+\(предыдущая\s+\S+\s+в архиве\)/, "Опубликована новая версия модели прогноза")
    .replace(/^Материализованы forecast-алерты региона\s+\S+\s+из скраббера\s+\((\d+) эпизодов\)/, "Угрозы по прогнозу обновлены: $1")
    .replace(/^Алерт\s+\S+:\s*(\w+)\s+—\s+(\w+)/, (_, a: string, b: string) => `Статус угрозы: ${ALERT_STATUS_RU[a] ?? a} — ${ALERT_STATUS_RU[b] ?? b}`)
    .replace(/(\d{4})-(\d{2})-(\d{2})/g, (_, y: string, m: string, d: string) => `${Number(d)} ${MONTHS_SHORT[Number(m) - 1]} ${y}`)
    .replace(/Цена ручного вмешательства/g, "Цена решения")
    .replace(/Cat-1/g, "кат. 1")
    .replace(/авиарейс\./g, "авиарейсов")
    .replace(/(\d)\.(\d+)(?=\s*(?:млн|%|п\.п\.|т(?![а-яё])))/g, "$1,$2")
    .replace(/\s{2,}/g, " ")
    .trim();
}
