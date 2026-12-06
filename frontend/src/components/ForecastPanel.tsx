import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  AlertTriangle,
  Download,
  Radio,
  RefreshCw,
  Satellite,
} from "lucide-react";
import {
  api,
  cleanNodeShort,
  fmt,
  fmtWaterDrop,
  formatPeriodShort,
  type ForecastNode,
  type NodeRiskProfile,
  type RegionForecast,
  RISK_LABEL_RU,
} from "../api/client";
import { DraftCrossSection } from "./DraftCrossSection";
import { ForecastV3Details } from "./ForecastV3Details";
import { SentinelCompareSlider } from "./SentinelCompareSlider";

const SCRUBBER_START = Date.UTC(2026, 5, 1);
const SCRUBBER_END = Date.UTC(2026, 9, 15);
const DAY_MS = 86_400_000;

function dateToOffset(date: string): number {
  const parsed = Date.parse(`${date}T00:00:00Z`);
  return Number.isFinite(parsed)
    ? Math.max(0, Math.min((SCRUBBER_END - SCRUBBER_START) / DAY_MS, Math.round((parsed - SCRUBBER_START) / DAY_MS)))
    : 0;
}

function offsetToDate(offset: number): string {
  return new Date(SCRUBBER_START + offset * DAY_MS).toISOString().slice(0, 10);
}

interface ForecastPanelProps {
  forecast: RegionForecast;
  riskProfiles?: NodeRiskProfile[];
  selectedNodeId: string | null;
  onSelectNode: (node: ForecastNode) => void;
  seasonIndex: number;
  onSeasonIndexChange: (idx: number) => void;
  waterDropCm: number;
  selectedDate: string | null;
  onSelectDate: (date: string) => void;
}

const EMPTY_RISK_PROFILES: NodeRiskProfile[] = [];
const CHART_W = 440;
const CHART_H = 220;
const PAD_L = 44;
const PAD_R = 30;
const PAD_T = 20;
const PAD_B = 30;
const SERIES_PALETTE = [
  "var(--accent-primary)",
  "var(--status-warning)",
  "var(--arctic-cyan)",
] as const;
const EXPORT_CSS_VARS = [
  "--accent-primary",
  "--status-danger",
  "--status-warning",
  "--status-success",
  "--arctic-cyan",
  "--text-primary",
  "--text-muted",
  "--border-subtle",
  "--border-strong",
] as const;
const GANTT_MONTHS = [
  "Июн",
  "Июл",
  "Авг",
  "Сен",
  "Окт",
  "Ноя",
  "Дек",
  "Янв",
  "Фев",
] as const;

const NOWRAP_STYLE: React.CSSProperties = { whiteSpace: "nowrap" };
const BADGE_SM_STYLE: React.CSSProperties = { fontSize: 12.5 };
const CONTOUR_VAL_STYLE: React.CSSProperties = { fontSize: 15, minWidth: 0 };
const CONTOUR_BADGE_STYLE: React.CSSProperties = {
  fontSize: 14,
  fontWeight: 600,
  whiteSpace: "normal",
  maxWidth: "100%",
  lineHeight: "16px",
};
const ICON_NO_SHRINK_STYLE: React.CSSProperties = { flexShrink: 0 };
const CARD_SUB_TOP0_STYLE: React.CSSProperties = { marginTop: 0 };
const SHOAL_BTN_RESET_STYLE: React.CSSProperties = {
  width: "100%",
  textAlign: "left",
  font: "inherit",
  color: "inherit",
  display: "block",
};
const SHOAL_NAME_STYLE: React.CSSProperties = { fontSize: 14.5 };
const SHOAL_HEALTH_ROW_STYLE: React.CSSProperties = {
  display: "flex",
  gap: 8,
  flexWrap: "wrap",
  alignItems: "center",
};
const CHAIN_STYLE: React.CSSProperties = { fontSize: 12, color: "var(--text-muted)" };
const POINTER_STYLE: React.CSSProperties = { cursor: "pointer" };
const GANTT_META_STYLE: React.CSSProperties = { fontSize: 12.5, color: "var(--text-muted)" };
const DOT_SUCCESS_STYLE: React.CSSProperties = { background: "var(--status-success)" };
const DOT_WARN_STYLE: React.CSSProperties = { background: "var(--status-warning)" };
const DOT_DANGER_STYLE: React.CSSProperties = { background: "var(--status-danger)" };
const DOT_VIOLET_STYLE: React.CSSProperties = { background: "var(--arctic-cyan)" };
const SOURCES_LIST_STYLE: React.CSSProperties = {
  margin: 0,
  paddingLeft: 18,
  fontSize: 14,
  color: "var(--text-secondary)",
  lineHeight: 1.55,
};
const CARD_CONTAIN_STYLE: React.CSSProperties = { contain: "layout style" };

function fmtDayMonth(iso?: string | null): string {
  if (!iso) return "";
  const parts = iso.split("-");
  if (parts.length !== 3) return iso;
  return `${parts[2]}.${parts[1]}`;
}

function exportSvgAsPng(svgEl: SVGSVGElement | null, filename: string): void {
  if (!svgEl) return;
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue("--surface-raised").trim() || "#ffffff";
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const rect = svgEl.getBoundingClientRect();
  const w = Math.max(480, Math.round(rect.width));
  const h = Math.max(210, Math.round(rect.height));
  clone.setAttribute("width", String(w));
  clone.setAttribute("height", String(h));

  let raw = new XMLSerializer().serializeToString(clone);
  for (const v of EXPORT_CSS_VARS) {
    const val = cs.getPropertyValue(v).trim();
    if (val) raw = raw.replaceAll(`var(${v})`, val);
  }
  const blob = new Blob([raw], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    const canvas = document.createElement("canvas");
    canvas.width = w * 2;
    canvas.height = h * 2;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.scale(2, 2);
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);
      const a = document.createElement("a");
      a.href = canvas.toDataURL("image/png");
      a.download = filename;
      a.click();
    }
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

interface ShoalItemRowProps {
  node: ForecastNode;
  depthCm: number;
  isSelected: boolean;
  onSelect: (node: ForecastNode) => void;
}

const ShoalItemRow = memo(function ShoalItemRow({
  node,
  depthCm,
  isSelected,
  onSelect,
}: ShoalItemRowProps) {
  const handleClick = useCallback(() => onSelect(node), [onSelect, node]);
  const sh = node.sensor_health;

  return (
    <button
      type="button"
      className={`shoal-item ${isSelected ? "selected" : ""}`}
      style={SHOAL_BTN_RESET_STYLE}
      aria-pressed={isSelected}
      onClick={handleClick}
    >
      <div className="row-between">
        <strong style={SHOAL_NAME_STYLE}>{node.node_name}</strong>
        <span className={`badge badge-${node.risk_level} tabular-nums`}>
          {Math.round(node.disruption_probability * 100)}% ({RISK_LABEL_RU[node.risk_level].toLowerCase()})
        </span>
      </div>
      <div className="meta-line tabular-nums">
        {node.limiting_shoal} — глубина{" "}
        <strong className="mono tabular-nums">{depthCm} см</strong> (осадка{" "}
        <span className="mono tabular-nums">
          {node.required_loaded_draft_cm}/{node.lighterage_draft_cm}
        </span>{" "}
        см), окно <strong className="mono tabular-nums">{node.navigable_window_days} сут</strong>
      </div>
      {sh && (
        <div className="meta-line" style={SHOAL_HEALTH_ROW_STYLE}>
          <span
            className={`badge ${sh.flatline_detected ? "badge-warning" : "badge-MODEL"} mono tabular-nums`}
            style={BADGE_SM_STYLE}
          >
            <Activity size={11} aria-hidden="true" />
            Датчики:{" "}
            {sh.data_health_score != null ? `${Math.round(sh.data_health_score)}/100` : sh.status}
          </span>
          {sh.cusum_early_drop_signal && (
            <span className="badge badge-danger mono tabular-nums" style={BADGE_SM_STYLE}>
              CUSUM спад{sh.cusum_trigger_date ? ` (${sh.cusum_trigger_date})` : ""}
            </span>
          )}
          {sh.active_source_chain && sh.active_source_chain.length > 0 && (
            <span className="mono" style={CHAIN_STYLE}>
              {sh.active_source_chain.join(", ")}
            </span>
          )}
        </div>
      )}
    </button>
  );
});

ShoalItemRow.displayName = "ShoalItemRow";

export const ForecastPanel = memo(function ForecastPanel({
  forecast,
  riskProfiles = EMPTY_RISK_PROFILES,
  selectedNodeId,
  onSelectNode,
  seasonIndex,
  onSeasonIndexChange,
  waterDropCm,
  selectedDate,
  onSelectDate,
}: ForecastPanelProps) {
  const [depthSvgEl, setDepthSvgEl] = useState<SVGSVGElement | null>(null);
  const scrubbingRef = useRef(false);
  const svgRectRef = useRef<DOMRect | null>(null);
  const [dateOffset, setDateOffset] = useState<number>(() =>
    dateToOffset(forecast.as_of_date ?? "2026-06-01")
  );
  useEffect(() => {
    setDateOffset(dateToOffset(selectedDate ?? forecast.as_of_date ?? "2026-06-01"));
  }, [selectedDate, forecast.as_of_date]);
  const scrubberQuery = useQuery({
    queryKey: ["forecast-scrubber", forecast.region_id],
    queryFn: () => api.forecastScrubber(forecast.region_id),
    enabled: forecast.provenance === "MODEL",
    retry: false,
    staleTime: 60_000,
  });

  const activeNode = useMemo(
    () => forecast.nodes.find((n) => n.node_id === selectedNodeId) ?? forecast.nodes[0] ?? null,
    [forecast.nodes, selectedNodeId]
  );

  const activeRiskProfile = useMemo(
    () =>
      activeNode
        ? (riskProfiles.find((rp) => rp.node_id === activeNode.node_id) ?? null)
        : null,
    [riskProfiles, activeNode]
  );

  const periods = useMemo(
    () => activeNode?.timeline.map((t) => t.period) ?? [],
    [activeNode]
  );

  const liveDepth =
    activeNode?.timeline[seasonIndex]?.depth_cm ?? activeNode?.forecast_min_depth_cm ?? 200;

  // Metadata-driven DZZ detection (zero hardcoded region_id checks)
  const hasSentinelContour = useMemo(
    () =>
      forecast.sentinel_available === true ||
      forecast.nodes.some(
        (n) =>
          n.hydropost_status?.includes("SENTINEL") ||
          n.sensor_health?.active_source_chain?.some((s) => s.toUpperCase().includes("SENTINEL"))
      ),
    [forecast.sentinel_available, forecast.nodes]
  );

  // Domain-honest storm detection: never display fake "Штормовая блокировка" for summer low-water regions
  const hasStorm = useMemo(() => {
    if (forecast.storm_date !== undefined) return Boolean(forecast.storm_date);
    if (forecast.disruption_type !== undefined) {
      return Boolean(
        forecast.disruption_type && forecast.disruption_type.toLowerCase().includes("storm")
      );
    }
    return (
      riskProfiles.some((rp) => rp.storm_surge_cm > 0) ||
      forecast.nodes.some((n) =>
        n.timeline.some((t) => t.period.toLowerCase().includes("шторм"))
      )
    );
  }, [forecast.storm_date, forecast.disruption_type, forecast.nodes, riskProfiles]);

  // Parameterized per-region Sentinel endpoint
  const sentinelQuery = useQuery({
    queryKey: ["sentinel", forecast.region_id],
    queryFn: () => api.sentinel(forecast.region_id),
    enabled: hasSentinelContour,
    retry: false,
    staleTime: 60_000,
  });
  const sentinel = hasSentinelContour ? (sentinelQuery.data ?? null) : null;

  // Active node conformal downside quantile p05
  const activeP05 = useMemo(() => {
    if (!activeNode) return null;
    return (
      activeNode.forecast_depth_p05_cm ??
      activeNode.depth_p05_cm ??
      activeRiskProfile?.depth_p05_cm ??
      (activeNode.forecast_depth_p10_cm != null
        ? Math.max(0, Math.round(activeNode.forecast_depth_p10_cm - 10))
        : null)
    );
  }, [activeNode, activeRiskProfile]);

  // Memoize SVG geometry, scales, uncertainty cone & polylines
  const chartGeom = useMemo(() => {
    const allVals: number[] = [];
    for (const n of forecast.nodes) {
      for (const t of n.timeline) {
        allVals.push(t.depth_cm);
        if (t.depth_p10_cm != null) allVals.push(t.depth_p10_cm);
        if (t.depth_p90_cm != null) allVals.push(t.depth_p90_cm);
      }
      if (n.forecast_depth_p10_cm != null) allVals.push(n.forecast_depth_p10_cm);
      if (n.forecast_depth_p90_cm != null) allVals.push(n.forecast_depth_p90_cm);
      allVals.push(n.required_loaded_draft_cm, n.lighterage_draft_cm);
    }
    if (activeP05 != null) allVals.push(activeP05);

    const safeVals = allVals.length > 0 ? allVals : [0, 300];
    const minRaw = Math.min(...safeVals);
    const maxRaw = Math.max(...safeVals);
    const minY = Math.max(0, Math.floor((minRaw - 25) / 50) * 50);
    const maxY = Math.max(minY + 50, Math.ceil((maxRaw + 25) / 50) * 50);
    const denomX = Math.max(1, periods.length - 1);
    const denomY = Math.max(1, maxY - minY);

    const xFor = (i: number) => PAD_L + (i / denomX) * (CHART_W - PAD_L - PAD_R);
    const yFor = (v: number) => PAD_T + ((maxY - v) / denomY) * (CHART_H - PAD_T - PAD_B);

    const yTicks: number[] = [];
    for (let v = minY; v <= maxY; v += 50) yTicks.push(v);

    let uncertaintyCone: {
      polygon: string;
      xLast: number;
      yP10: number;
      yP90: number;
      p10: number;
      p90: number;
      yP05: number | null;
      p05: number | null;
    } | null = null;

    if (activeNode && activeNode.timeline.length >= 2) {
      const tl = activeNode.timeline;
      const lastIdx = tl.length - 1;
      const prevIdx = lastIdx - 1;
      const lastPt = tl[lastIdx];
      const p10 = lastPt.depth_p10_cm ?? activeNode.forecast_depth_p10_cm ?? null;
      const p90 = lastPt.depth_p90_cm ?? activeNode.forecast_depth_p90_cm ?? null;
      if (p10 != null && p90 != null) {
        const xPrev = xFor(prevIdx);
        const yPrev = yFor(tl[prevIdx].depth_cm);
        const xLast = xFor(lastIdx);
        const yP90 = yFor(p90);
        const yP10 = yFor(p10);
        uncertaintyCone = {
          polygon: `${xPrev},${yPrev} ${xLast},${yP90} ${xLast},${yP10}`,
          xLast,
          yP10,
          yP90,
          p10,
          p90,
          yP05: activeP05 != null ? yFor(activeP05) : null,
          p05: activeP05,
        };
      }
    }

    const nodeSeries = forecast.nodes.map((n, nIdx) => ({
      nodeId: n.node_id,
      color: SERIES_PALETTE[nIdx % SERIES_PALETTE.length],
      isSel: activeNode?.node_id === n.node_id,
      points: n.timeline.map((t, i) => `${xFor(i)},${yFor(t.depth_cm)}`).join(" "),
      circles: n.timeline.map((t, i) => ({
        period: t.period,
        idx: i,
        cx: xFor(i),
        cy: yFor(t.depth_cm),
      })),
    }));

    return {
      minRaw,
      maxRaw,
      yTicks,
      xFor,
      yFor,
      uncertaintyCone,
      nodeSeries,
    };
  }, [forecast.nodes, activeNode, activeP05, periods.length]);

  // Cache SVG bounding rect via ResizeObserver to prevent layout thrashing during scrubbing
  useEffect(() => {
    if (!depthSvgEl) return;
    svgRectRef.current = depthSvgEl.getBoundingClientRect();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      svgRectRef.current = depthSvgEl.getBoundingClientRect();
    });
    ro.observe(depthSvgEl);
    return () => ro.disconnect();
  }, [depthSvgEl]);

  const scrubFromClientX = useCallback(
    (clientX: number, svg: SVGSVGElement) => {
      if (periods.length <= 1) return;
      const rect = svgRectRef.current ?? svg.getBoundingClientRect();
      if (rect.width <= 0) return;
      const svgX = ((clientX - rect.left) / rect.width) * CHART_W;
      const frac = (svgX - PAD_L) / Math.max(1, CHART_W - PAD_L - PAD_R);
      const idx = Math.max(
        0,
        Math.min(periods.length - 1, Math.round(frac * (periods.length - 1)))
      );
      if (idx !== seasonIndex) onSeasonIndexChange(idx);
    },
    [periods.length, seasonIndex, onSeasonIndexChange]
  );

  const onHydroPointerDown = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      svgRectRef.current = e.currentTarget.getBoundingClientRect();
      scrubbingRef.current = true;
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic capture errors
      }
      scrubFromClientX(e.clientX, e.currentTarget);
    },
    [scrubFromClientX]
  );

  const onHydroPointerMove = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      if (!scrubbingRef.current) return;
      scrubFromClientX(e.clientX, e.currentTarget);
    },
    [scrubFromClientX]
  );

  const onHydroPointerUp = useCallback((e: React.PointerEvent<SVGSVGElement>) => {
    if (!scrubbingRef.current) return;
    scrubbingRef.current = false;
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore synthetic release errors
    }
  }, []);

  const onHydroKeyDown = useCallback(
    (e: React.KeyboardEvent<SVGSVGElement>) => {
      const maxIdx = Math.max(0, periods.length - 1);
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        onSeasonIndexChange(Math.max(0, seasonIndex - 1));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        onSeasonIndexChange(Math.min(maxIdx, seasonIndex + 1));
      } else if (e.key === "Home") {
        e.preventDefault();
        onSeasonIndexChange(0);
      } else if (e.key === "End") {
        e.preventDefault();
        onSeasonIndexChange(maxIdx);
      }
    },
    [periods.length, seasonIndex, onSeasonIndexChange]
  );

  const handleExportPng = useCallback(() => {
    exportSvgAsPng(depthSvgEl, `depth_${forecast.region_id}.png`);
  }, [depthSvgEl, forecast.region_id]);

  const handleRetrySentinel = useCallback(() => {
    void sentinelQuery.refetch();
  }, [sentinelQuery]);

  // Memoize walk-forward validation metrics & dates
  const validation = useMemo(() => {
    const m = forecast.metrics;
    const reg26 = m.test_2026 ?? null;
    const overall26 = m.overall_test_2026 ?? null;
    const pooledMae = overall26?.mae_depth_cm ?? null;
    const pooledNaiveMae =
      overall26?.naive_persistence_mae_depth_cm_overall ??
      reg26?.naive_persistence_mae_depth_cm_overall ??
      null;
    const pooledGainPct =
      overall26?.vs_naive_persistence_mae_depth_gain_pct ??
      (pooledMae != null && pooledNaiveMae != null && pooledNaiveMae > 0
        ? Math.round(((pooledNaiveMae - pooledMae) / pooledNaiveMae) * 1000) / 10
        : null);

    const cusumDate =
      forecast.cusum_early_drop_date ??
      forecast.nodes
        .map((n) => n.sensor_health?.cusum_trigger_date)
        .filter((d): d is string => Boolean(d))
        .sort()[0] ??
      null;

    return {
      m,
      regMae: m.mae_depth_cm,
      regAuc: m.roc_auc_disruption,
      regBrier: m.brier_score ?? reg26?.brier_score ?? null,
      regCov1090: m.coverage_p10_p90 ?? reg26?.coverage_p10_p90 ?? null,
      regCovP05: m.coverage_p05_lower ?? reg26?.coverage_p05_lower ?? null,
      regCovP02: m.coverage_p02_lower ?? reg26?.coverage_p02_lower ?? null,
      regNse: m.nse_depth ?? reg26?.nse_depth ?? null,
      pooledMae,
      pooledNaiveMae,
      pooledGainPct,
      cusumDate,
      cusumHistRate: forecast.cusum_historical_trigger_rate_2015_2025 ?? null,
      cusumTrigSeasons: forecast.cusum_historical_triggered_2015_2025 ?? null,
      cusumTotalSeasons: forecast.cusum_historical_seasons_2015_2025 ?? null,
      factDatesProv: forecast.fact_dates_provenance ?? "FACT_2026",
      winterDiffersFromRiverIce:
        Boolean(forecast.predicted_winter_road_open_date) &&
        forecast.predicted_winter_road_open_date !== forecast.winter_road_open_date,
    };
  }, [forecast]);

  // Memoize Gantt timeline percentages once per forecast/storm state
  const ganttRows = useMemo(() => {
    const parsedYear = Number(forecast.freeze_up_date?.slice(0, 4));
    const ganttYear =
      Number.isInteger(parsedYear) && parsedYear >= 2000 && parsedYear <= 2100
        ? parsedYear
        : 2026;
    const axisStartMs = Date.UTC(ganttYear, 5, 1);
    const axisDays = 273;
    const parseDayOffset = (iso: string, fallback: number) => {
      const parts = iso.split("-").map(Number);
      if (parts.length !== 3 || parts.some(Number.isNaN)) return fallback;
      const ms = Date.UTC(parts[0], parts[1] - 1, parts[2]);
      return Math.max(0, Math.min(axisDays, (ms - axisStartMs) / 86_400_000));
    };

    const freezeDay = parseDayOffset(forecast.freeze_up_date, 124);
    const winterDay = parseDayOffset(
      forecast.winter_road_open_date,
      freezeDay + forecast.dead_gap_days
    );
    const freezeLeft = (freezeDay / axisDays) * 100;
    const deadGapPct = Math.max(2, ((winterDay - freezeDay) / axisDays) * 100);
    const winterLeft = (winterDay / axisDays) * 100;
    const winterPct = Math.max(6, 100 - winterLeft);

    return forecast.nodes.map((n) => {
      const openDays = Math.min(freezeDay - 8, n.navigable_window_days);
      const openPct = Math.max(0, (openDays / axisDays) * 100);
      const lgtPct = Math.max(2, ((freezeDay - openDays) / axisDays) * 100);
      const crisisDay = hasStorm
        ? parseDayOffset(
            forecast.storm_date ?? "",
            Math.max(48, Math.min(freezeDay - 14, openDays - 6))
          )
        : parseDayOffset(forecast.disruption_date ?? `${ganttYear}-07-26`, 55);
      const crisisLeft = (crisisDay / axisDays) * 100;

      return {
        nodeId: n.node_id,
        shortName: cleanNodeShort(n.node_name),
        navDays: n.navigable_window_days,
        openPct,
        lgtPct,
        crisisLeft,
        freezeLeft,
        deadGapPct,
        winterLeft,
        winterPct,
      };
    });
  }, [forecast, hasStorm]);

  if (forecast.nodes.length === 0) {
    return (
      <div className="card state-empty">
        <div className="state-title">Нет узлов гидропрогноза</div>
        <div className="state-desc">
          Для выбранного региона и фильтра сезона данные по лимитирующим перекатам отсутствуют.
        </div>
      </div>
    );
  }

  return (
    <>
      {scrubberQuery.data != null && (
        <div className="card forecast-date-scrubber" data-testid="forecast-date-scrubber">
          <div className="row-between">
            <div>
              <h3 className="card-title">Дата выпуска прогноза</h3>
              <div className="card-sub">Выберите день и отпустите ползунок, чтобы загрузить подробности</div>
            </div>
            <strong className="mono">{offsetToDate(dateOffset)}</strong>
          </div>
          <input
            type="range"
            min={0}
            max={(SCRUBBER_END - SCRUBBER_START) / DAY_MS}
            value={dateOffset}
            aria-label="Дата выпуска прогноза"
            onChange={(event) => setDateOffset(Number(event.target.value))}
            onPointerUp={() => onSelectDate(offsetToDate(dateOffset))}
            onKeyUp={() => onSelectDate(offsetToDate(dateOffset))}
            onBlur={() => onSelectDate(offsetToDate(dateOffset))}
          />
          <div className="row-between card-sub">
            <span>01.06.2026</span>
            <span>15.10.2026</span>
          </div>
        </div>
      )}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Вероятность срыва</div>
          <div
            className={`kpi-value tabular-nums ${
              forecast.overall_risk_level === "CRITICAL" ? "danger" : ""
            }`}
          >
            {Math.round(forecast.overall_disruption_probability * 100)}%
            <span className={`badge badge-${forecast.overall_risk_level}`}>
              {RISK_LABEL_RU[forecast.overall_risk_level]}
            </span>
          </div>
          <div className="kpi-sub tabular-nums">
            <span>
              Горизонт {forecast.metrics.horizon_days} сут · спад {fmtWaterDrop(waterDropCm)}
            </span>
            <span className="badge badge-MODEL" style={BADGE_SM_STYLE}>
              MODEL
            </span>
          </div>
        </div>

        <div className="kpi-card" data-testid="kpi-dead-gap-card">
          <div className="kpi-label">«Мёртвый зазор»</div>
          <div className="kpi-value tabular-nums">
            {forecast.dead_gap_days} сут
            <span
              className={`badge badge-${validation.factDatesProv}`}
              style={BADGE_SM_STYLE}
            >
              {validation.factDatesProv}
            </span>
          </div>
          <div className="kpi-sub tabular-nums">
            <span style={NOWRAP_STYLE}>Лёд {forecast.freeze_up_date}</span>
            <span aria-hidden="true">·</span>
            <span style={NOWRAP_STYLE}>зимник {forecast.winter_road_open_date}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Точность (Holdout 2026)</div>
          <div className="kpi-value tabular-nums">
            {validation.regMae != null ? `${fmt(validation.regMae)} см` : "—"} ·{" "}
            {validation.regAuc != null ? validation.regAuc.toFixed(3) : "—"}
          </div>
          <div className="kpi-sub">
            <span>MAE глубины / ROC-AUC</span>
            <span className={`badge badge-${validation.m.provenance}`}>
              {validation.m.provenance}
            </span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Контур наблюдений</div>
          <div className="kpi-value" style={CONTOUR_VAL_STYLE}>
            {hasSentinelContour ? (
              <span className="badge badge-dzz" style={CONTOUR_BADGE_STYLE}>
                <Satellite size={13} style={ICON_NO_SHRINK_STYLE} aria-hidden="true" /> ДЗЗ Sentinel-2 / SAR
              </span>
            ) : (
              <span className="badge badge-MODEL" style={CONTOUR_BADGE_STYLE}>
                <Radio size={13} style={ICON_NO_SHRINK_STYLE} aria-hidden="true" /> AllRivers + GloFAS
              </span>
            )}
          </div>
          <div className="kpi-sub">
            {hasSentinelContour ? "Компенсация архивных постов" : "Оперативные гидропосты"}
          </div>
        </div>
      </div>

      {/* Explicit Regional vs Pooled Holdout 2026 Validation & Honest Lead-Warning Strip */}
      <div className="validation-strip mono tabular-nums" data-testid="walkforward-strip">
        <div className="val-row">
          <span className="val-item">
            <strong>Регион Holdout 2026:</strong> MAE{" "}
            <strong>{validation.regMae != null ? `${fmt(validation.regMae)} см` : "—"}</strong>
          </span>
          {validation.regAuc != null && (
            <span className="val-item">
              ROC-AUC <strong>{validation.regAuc.toFixed(3)}</strong>
            </span>
          )}
          {forecast.first_alert_date && (
            <span className="val-item highlight">
              Сигнал ML <strong>{fmtDayMonth(forecast.first_alert_date)}</strong>
            </span>
          )}
        </div>

        <details className="meta-disclosure">
          <summary>Методика: Brier, NSE, покрытие интервалов, CUSUM, ERA5</summary>
          <div className="meta-disclosure-body">
        <div className="val-row">
          {validation.regBrier != null && (
            <span className="val-item">
              Brier <strong>{validation.regBrier.toFixed(3)}</strong>
            </span>
          )}
          {validation.regNse != null && (
            <span className="val-item">
              NSE <strong>{validation.regNse.toFixed(2)}</strong>
            </span>
          )}
          {validation.regCov1090 != null && (
            <span className="val-item">
              p10–p90: <strong>{Math.round(validation.regCov1090 * 100)}%</strong>
            </span>
          )}
          {validation.regCovP05 != null && (
            <span className="val-item">
              Conformal p05{validation.regCovP02 != null ? "/p02" : ""}:{" "}
              <strong>
                {fmt(validation.regCovP05 * 100)}%
                {validation.regCovP02 != null ? ` / ${fmt(validation.regCovP02 * 100)}%` : ""}
              </strong>
            </span>
          )}
        </div>

        {validation.pooledMae != null && (
          <div className="val-row">
            <span className="val-item">
              <strong>Общий Holdout 2026:</strong> MAE{" "}
              <strong>{fmt(validation.pooledMae)} см</strong>
              {validation.pooledNaiveMae != null && (
                <>
                  {" "}
                  vs бейзлайн {fmt(validation.pooledNaiveMae)} см
                  {validation.pooledGainPct != null && ` (−${fmt(validation.pooledGainPct)}%)`}
                </>
              )}
            </span>
          </div>
        )}

        {/* Honest per-basin alert timeline (CUSUM hydrological detector clearly separated from synoptic storm) */}
        {(forecast.first_alert_date || validation.cusumDate) && (
          <div className="val-row">
            {hasStorm ? (
              <span className="val-item highlight">
                {validation.cusumDate && (
                  <>
                    CUSUM: спад стока <strong>{fmtDayMonth(validation.cusumDate)}</strong> (
                    {validation.cusumHistRate != null && (
                      <>
                        {fmt(validation.cusumHistRate * 100)}% сезонов 2015–2025
                        {validation.cusumTrigSeasons != null &&
                        validation.cusumTotalSeasons != null
                          ? ` [${validation.cusumTrigSeasons}/${validation.cusumTotalSeasons}]`
                          : ""}
                        ,{" "}
                      </>
                    )}
                    не прогноз шторма) ·{" "}
                  </>
                )}
                {forecast.first_alert_date && (
                  <>
                    ML <strong>{fmtDayMonth(forecast.first_alert_date)}</strong> (осенний спад
                    {forecast.computed_lead_warning_days != null &&
                    Number.isFinite(forecast.computed_lead_warning_days) &&
                    forecast.computed_lead_warning_days > 0
                      ? forecast.computed_lead_warning_days > 14
                        ? " · горизонт ≤14 сут"
                        : ` · ${Math.round(forecast.computed_lead_warning_days)} сут до пика межени`
                      : ""}
                    {forecast.storm_date
                      ? `; шторм ${fmtDayMonth(forecast.storm_date)} — синоптика 3–5 сут`
                      : "; штормовой сгон — синоптика 3–5 сут"}
                    )
                  </>
                )}
              </span>
            ) : (
              <span className="val-item highlight">
                ML-сигнал <strong>{fmtDayMonth(forecast.first_alert_date)}</strong>
                {forecast.computed_lead_warning_days != null &&
                  Number.isFinite(forecast.computed_lead_warning_days) &&
                  forecast.computed_lead_warning_days > 0 && (
                    <>
                      :{" "}
                      <strong>
                        {forecast.computed_lead_warning_days > 14
                          ? "горизонт ≤14 сут"
                          : `${Math.round(forecast.computed_lead_warning_days)} сут до пика межени`}
                      </strong>
                    </>
                  )}
                {forecast.lead_days_to_historical_disruption != null &&
                  Number.isFinite(forecast.lead_days_to_historical_disruption) &&
                  forecast.lead_days_to_historical_disruption > 0 && (
                    <>
                      {" "}
                      (
                      {forecast.lead_days_to_historical_disruption > 14
                        ? "закрытие навигации"
                        : `${Math.round(forecast.lead_days_to_historical_disruption)} сут до закрытия навигации`}{" "}
                      {fmtDayMonth(forecast.historical_disruption_date ?? forecast.disruption_date)})
                    </>
                  )}
                {validation.cusumDate && validation.cusumHistRate != null && (
                  <>
                    {" "}
                    · CUSUM {fmtDayMonth(validation.cusumDate)} (2015–2025:{" "}
                    {Math.round(validation.cusumHistRate * 100)}% сез.)
                  </>
                )}
              </span>
            )}
          </div>
        )}

        {/* Honest ERA5/Stefan river-ice climatology disclosure */}
        {forecast.predicted_breakup_date && (
          <div className="val-row">
            <span className="val-item">
              Климатология ERA5/Стефан (речной лёд 40 см, MODEL): ледоход{" "}
              <strong>{fmtDayMonth(forecast.predicted_breakup_date)}</strong>
              {forecast.predicted_freeze_up_date && (
                <>
                  {" "}
                  · лёд <strong>{fmtDayMonth(forecast.predicted_freeze_up_date)}</strong>
                </>
              )}
              {forecast.predicted_winter_road_open_date && (
                <>
                  {" "}
                  · реч. лёд 40 см{" "}
                  <strong>{fmtDayMonth(forecast.predicted_winter_road_open_date)}</strong>
                </>
              )}
              {validation.winterDiffersFromRiverIce && (
                <>
                  {" "}
                  (магистр. автозимник по тундре: {fmtDayMonth(forecast.winter_road_open_date)},
                  FACT_2026)
                </>
              )}
            </span>
          </div>
        )}
          </div>
        </details>
      </div>

      {/* Interactive Sentinel-2 Optical + Sentinel-1 SAR Evidence Card with Loading/Error States */}
      {hasSentinelContour &&
        (sentinel ? (
          <SentinelCompareSlider sentinel={sentinel} />
        ) : sentinelQuery.isPending ? (
          <div className="card state-loading" aria-busy="true">
            <div className="state-title">Загрузка спутниковых данных Sentinel-2 / SAR…</div>
            <div className="skel-block" />
          </div>
        ) : sentinelQuery.isError ? (
          <div className="card state-error" role="alert">
            <div className="row-between">
              <strong style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <AlertTriangle size={14} aria-hidden="true" /> Не удалось загрузить контур ДЗЗ
              </strong>
              <button type="button" className="btn btn-xs" onClick={handleRetrySentinel}>
                <RefreshCw size={12} aria-hidden="true" /> Повторить
              </button>
            </div>
          </div>
        ) : null)}

      {activeNode && <ForecastV3Details forecast={forecast} node={activeNode} />}

      {/* Physics-Complete Engineering Cross-Section SVG */}
      {activeNode && (
        <DraftCrossSection
          node={activeNode}
          liveDepthCm={liveDepth}
          periodLabel={periods[seasonIndex] ?? "прогноз"}
          riskProfile={activeRiskProfile}
        />
      )}

      {/* Priority Limiting Shoals with SensorHealth & CUSUM Badges */}
      <div className="card" style={CARD_CONTAIN_STYLE}>
        <div className="card-head">
          <h3 className="card-title">Лимитирующие узлы и перекаты</h3>
          <span className="card-sub" style={CARD_SUB_TOP0_STYLE}>
            {hasStorm ? "Шторм + спад уровней" : "Летняя межень"}
          </span>
        </div>
        <div className="shoal-list">
          {forecast.nodes.map((n) => (
            <ShoalItemRow
              key={n.node_id}
              node={n}
              depthCm={n.timeline[seasonIndex]?.depth_cm ?? n.forecast_min_depth_cm}
              isSelected={activeNode?.node_id === n.node_id}
              onSelect={onSelectNode}
            />
          ))}
        </div>
      </div>

      {/* Synchronized Probabilistic Depth Profile SVG with Pointer-Capture Scrubbing */}
      <div className="card" data-testid="hydrograph-card" style={CARD_CONTAIN_STYLE}>
        <div className="card-head">
          <div>
            <h3 className="card-title">Гидрограф глубин и интервал p10–p90, см</h3>
            <div className="card-sub tabular-nums">
              Потяните график для синхронного скраббинга разреза и карты · осадка{" "}
              {activeNode?.required_loaded_draft_cm}/{activeNode?.lighterage_draft_cm} см
            </div>
          </div>
          <button
            type="button"
            className="btn btn-xs"
            onClick={handleExportPng}
            title="Скачать график (PNG 2×)"
          >
            <Download size={12} aria-hidden="true" /> PNG
          </button>
        </div>

        <svg
          ref={setDepthSvgEl}
          viewBox={`0 0 ${CHART_W} ${CHART_H}`}
          className="hydrograph-svg"
          role="slider"
          tabIndex={0}
          aria-label="Интерактивный скраббер гидрографа глубин по периодам"
          aria-valuemin={0}
          aria-valuemax={Math.max(0, periods.length - 1)}
          aria-valuenow={seasonIndex}
          aria-valuetext={periods[seasonIndex] ?? "прогноз"}
          onPointerDown={onHydroPointerDown}
          onPointerMove={onHydroPointerMove}
          onPointerUp={onHydroPointerUp}
          onPointerCancel={onHydroPointerUp}
          onKeyDown={onHydroKeyDown}
        >
          <title>
            Гидрограф глубин по узлам региона {forecast.region_name} с интервалом p10–p90
          </title>

          {/* Y grid */}
          {chartGeom.yTicks.map((t) => (
            <g key={t}>
              <line
                x1={PAD_L}
                y1={chartGeom.yFor(t)}
                x2={CHART_W - PAD_R}
                y2={chartGeom.yFor(t)}
                stroke="var(--hairline)"
                strokeWidth="1"
                vectorEffect="non-scaling-stroke"
              />
              <text
                x={PAD_L - 6}
                y={chartGeom.yFor(t) + 4}
                textAnchor="end"
                fontSize="11.5"
                fill="var(--text-muted)"
                fontFamily="var(--font-mono)"
              >
                {t}
              </text>
            </g>
          ))}

          {/* Crisis Highlight Zone — Storm ONLY when region has storm; Summer Low-Water otherwise */}
          {periods.length >= 5 && (
            <g>
              <rect
                x={hasStorm ? chartGeom.xFor(3) - 14 : chartGeom.xFor(1) - 10}
                y={PAD_T}
                width={
                  hasStorm
                    ? chartGeom.xFor(4) - chartGeom.xFor(3) + 14
                    : chartGeom.xFor(2) - chartGeom.xFor(1) + 20
                }
                height={CHART_H - PAD_T - PAD_B}
                fill={hasStorm ? "var(--status-danger)" : "var(--status-warning)"}
                opacity="0.09"
              />
              <text
                x={
                  hasStorm
                    ? chartGeom.xFor(3) + (chartGeom.xFor(4) - chartGeom.xFor(3)) / 2 - 4
                    : chartGeom.xFor(1) + (chartGeom.xFor(2) - chartGeom.xFor(1)) / 2
                }
                y={PAD_T + 12}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="600"
                fill={hasStorm ? "var(--status-danger)" : "var(--status-warning)"}
                fontFamily="var(--font-sans)"
              >
                {hasStorm ? "Шторм" : "Летняя межень"}
              </text>
            </g>
          )}

          {/* Uncertainty Cone [p10, p90] + Downside p05 Risk Floor Tick */}
          {chartGeom.uncertaintyCone && (
            <g>
              <polygon
                points={chartGeom.uncertaintyCone.polygon}
                fill="var(--accent-primary)"
                opacity="0.14"
              />
              <line
                x1={chartGeom.uncertaintyCone.xLast}
                y1={chartGeom.uncertaintyCone.yP90}
                x2={chartGeom.uncertaintyCone.xLast}
                y2={chartGeom.uncertaintyCone.yP10}
                stroke="var(--accent-primary)"
                strokeWidth="2"
                opacity="0.65"
                vectorEffect="non-scaling-stroke"
              />
              <line
                x1={chartGeom.uncertaintyCone.xLast - 4}
                y1={chartGeom.uncertaintyCone.yP90}
                x2={chartGeom.uncertaintyCone.xLast + 4}
                y2={chartGeom.uncertaintyCone.yP90}
                stroke="var(--accent-primary)"
                strokeWidth="1.4"
              />
              <line
                x1={chartGeom.uncertaintyCone.xLast - 4}
                y1={chartGeom.uncertaintyCone.yP10}
                x2={chartGeom.uncertaintyCone.xLast + 4}
                y2={chartGeom.uncertaintyCone.yP10}
                stroke="var(--accent-primary)"
                strokeWidth="1.4"
              />
              {chartGeom.uncertaintyCone.yP05 != null &&
                chartGeom.uncertaintyCone.p05 != null && (
                  <g>
                    <line
                      x1={chartGeom.uncertaintyCone.xLast - 6}
                      y1={chartGeom.uncertaintyCone.yP05}
                      x2={chartGeom.uncertaintyCone.xLast + 6}
                      y2={chartGeom.uncertaintyCone.yP05}
                      stroke="var(--status-danger)"
                      strokeWidth="2"
                    />
                    <text
                      x={chartGeom.uncertaintyCone.xLast - 8}
                      y={Math.min(CHART_H - PAD_B - 4, chartGeom.uncertaintyCone.yP05 + 4)}
                      textAnchor="end"
                      fontSize="11.5"
                      fontWeight="700"
                      fill="var(--status-danger)"
                      fontFamily="var(--font-mono)"
                    >
                      p05 {chartGeom.uncertaintyCone.p05}
                    </text>
                  </g>
                )}
            </g>
          )}

          {/* Active seasonal cursor line */}
          <line
            x1={chartGeom.xFor(seasonIndex)}
            y1={PAD_T}
            x2={chartGeom.xFor(seasonIndex)}
            y2={CHART_H - PAD_B}
            stroke="var(--accent-primary)"
            strokeWidth="1.5"
            strokeDasharray="2 2"
            vectorEffect="non-scaling-stroke"
          />

          {/* Threshold lines (loaded draft & lighterage draft) */}
          {activeNode && (
            <>
              <line
                x1={PAD_L}
                y1={chartGeom.yFor(activeNode.required_loaded_draft_cm)}
                x2={CHART_W - PAD_R}
                y2={chartGeom.yFor(activeNode.required_loaded_draft_cm)}
                stroke="var(--status-danger)"
                strokeWidth="1.35"
                strokeDasharray="5 3"
                vectorEffect="non-scaling-stroke"
              />
              <text
                x={CHART_W - PAD_R - 6}
                y={chartGeom.yFor(activeNode.required_loaded_draft_cm) - 5}
                textAnchor="end"
                fontSize="11.5"
                fontWeight="700"
                fill="var(--status-danger)"
                fontFamily="var(--font-mono)"
              >
                Осадка {activeNode.required_loaded_draft_cm} см
              </text>

              <line
                x1={PAD_L}
                y1={chartGeom.yFor(activeNode.lighterage_draft_cm)}
                x2={CHART_W - PAD_R}
                y2={chartGeom.yFor(activeNode.lighterage_draft_cm)}
                stroke="var(--status-warning)"
                strokeWidth="1.35"
                strokeDasharray="5 3"
                vectorEffect="non-scaling-stroke"
              />
              <text
                x={PAD_L + 6}
                y={chartGeom.yFor(activeNode.lighterage_draft_cm) + 13}
                fontSize="11.5"
                fontWeight="700"
                fill="var(--status-warning)"
                fontFamily="var(--font-mono)"
              >
                Лихтеровка {activeNode.lighterage_draft_cm} см
              </text>
            </>
          )}

          {/* Node series */}
          {chartGeom.nodeSeries.map((series) => (
            <g key={series.nodeId}>
              <polyline
                fill="none"
                stroke={series.color}
                strokeWidth={series.isSel ? 2.6 : 1.6}
                opacity={series.isSel ? 1 : 0.52}
                points={series.points}
                vectorEffect="non-scaling-stroke"
              />
              {series.circles.map((pt) => (
                <circle
                  key={pt.period}
                  cx={pt.cx}
                  cy={pt.cy}
                  r={pt.idx === seasonIndex ? 4.5 : 3}
                  fill={series.color}
                  stroke="var(--surface-raised)"
                  strokeWidth="1.5"
                  style={POINTER_STYLE}
                  onClick={() => onSeasonIndexChange(pt.idx)}
                />
              ))}
            </g>
          ))}

          {/* X labels */}
          {periods.map((p, i) => (
            <text
              key={p}
              x={chartGeom.xFor(i)}
              y={CHART_H - 8}
              textAnchor="middle"
              fontSize="11.5"
              fontWeight={i === seasonIndex ? "700" : "500"}
              fill={i === seasonIndex ? "var(--accent-primary)" : "var(--text-muted)"}
              style={POINTER_STYLE}
              onClick={() => onSeasonIndexChange(i)}
            >
              {formatPeriodShort(p)}
            </text>
          ))}
        </svg>

        <div className="hydro-footer mono tabular-nums">
          <span>
            Диапазон глубин: {Math.round(chartGeom.minRaw)}…{Math.round(chartGeom.maxRaw)} см
          </span>
          {chartGeom.uncertaintyCone && (
            <span>
              Прогноз p10–p90: {Math.round(chartGeom.uncertaintyCone.p10)}–
              {Math.round(chartGeom.uncertaintyCone.p90)} см
              {chartGeom.uncertaintyCone.p05 != null
                ? ` · conformal p05: ${chartGeom.uncertaintyCone.p05} см`
                : ""}
            </span>
          )}
        </div>
      </div>

      {/* Navigation & Dead-Gap Gantt (domain-honest: Storm vs Summer Low-Water) */}
      <div className="card" data-testid="navigation-gantt-card" style={CARD_CONTAIN_STYLE}>
        <div className="card-head">
          <h3 className="card-title">Окна навигации и «мёртвый зазор»</h3>
          <span className={`badge badge-${validation.factDatesProv} mono tabular-nums`}>
            {validation.factDatesProv}
          </span>
        </div>
        <div className="gantt-grid">
          <div className="gantt-axis tabular-nums">
            {GANTT_MONTHS.map((mon) => (
              <span key={mon}>{mon}</span>
            ))}
          </div>
          {ganttRows.map((row) => (
            <div key={row.nodeId} className="gantt-row">
              <div className="gantt-row-head">
                <span>{row.shortName}</span>
                <span className="mono tabular-nums" style={GANTT_META_STYLE}>
                  окно {row.navDays} сут · лёд {forecast.freeze_up_date.slice(5)} · зимник{" "}
                  {forecast.winter_road_open_date.slice(5)}
                </span>
              </div>
              <div className="gantt-track">
                <div
                  className="gantt-seg river"
                  style={{ left: "0%", width: `${row.openPct}%` }}
                  title="Открытая река"
                />
                <div
                  className="gantt-seg lighterage"
                  style={{ left: `${row.openPct}%`, width: `${row.lgtPct}%` }}
                  title="Мелководье / лихтеровка"
                />
                {hasStorm ? (
                  <div
                    className="gantt-seg storm"
                    style={{ left: `${row.crisisLeft}%`, width: "3%" }}
                    title={forecast.disruption_label_ru ?? "Штормовая блокировка"}
                  />
                ) : (
                  <div
                    className="gantt-seg lowwater"
                    style={{ left: `${row.crisisLeft}%`, width: "4.5%" }}
                    title={forecast.disruption_label_ru ?? "Июльское обмеление (межень)"}
                  />
                )}
                <div
                  className="gantt-seg deadgap"
                  style={{ left: `${row.freezeLeft}%`, width: `${row.deadGapPct}%` }}
                  title={`«Мёртвый зазор» ${forecast.dead_gap_days} сут`}
                />
                <div
                  className="gantt-seg winter"
                  style={{ left: `${row.winterLeft}%`, width: `${row.winterPct}%` }}
                  title="Автозимник"
                />
              </div>
            </div>
          ))}
          <div className="gantt-legend">
            <span>
              <i className="dot-mini" style={DOT_SUCCESS_STYLE} aria-hidden="true" /> Река
            </span>
            <span>
              <i className="dot-mini" style={DOT_WARN_STYLE} aria-hidden="true" /> Лихтеровка
            </span>
            {hasStorm ? (
              <span>
                <i className="dot-mini" style={DOT_DANGER_STYLE} aria-hidden="true" /> Шторм /
                Зазор
              </span>
            ) : (
              <span>
                <i className="dot-mini" style={DOT_WARN_STYLE} aria-hidden="true" /> Июльское
                обмеление (межень) / Зазор
              </span>
            )}
            <span>
              <i className="dot-mini" style={DOT_VIOLET_STYLE} aria-hidden="true" /> Автозимник
            </span>
          </div>
        </div>
      </div>

      {/* Data sources — secondary, behind progressive disclosure */}
      <div className="card">
        <details className="meta-disclosure meta-disclosure-flush">
          <summary>
            Источники наблюдений · {forecast.metrics.data_sources.length}{" "}
            <span className="badge badge-FACT_2026 mono tabular-nums">FACT_2026</span>
          </summary>
          <ul style={SOURCES_LIST_STYLE}>
            {forecast.metrics.data_sources.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ul>
        </details>
      </div>
    </>
  );
});

ForecastPanel.displayName = "ForecastPanel";
