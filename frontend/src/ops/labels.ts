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

/** Replaces backend provenance / source codes inside a free-text note with their Russian captions. */
export function humanizeCodes(text: string | null | undefined): string {
  if (!text) return "";
  return text.replace(CODE_RE, (code) => PROV_RU[code] ?? SOURCE_RU[code] ?? code);
}
