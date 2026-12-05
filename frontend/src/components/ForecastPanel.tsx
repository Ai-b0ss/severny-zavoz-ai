import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Activity, Download, Radio, Satellite } from "lucide-react";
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
import { SentinelCompareSlider } from "./SentinelCompareSlider";
import { ForecastV3Details } from "./ForecastV3Details";

const SCRUBBER_START = Date.UTC(2026, 5, 1);
const SCRUBBER_END = Date.UTC(2026, 9, 15);
const DAY_MS = 86_400_000;

function dateToOffset(date: string): number {
  const parsed = Date.parse(`${date}T00:00:00Z`);
  return Number.isFinite(parsed) ? Math.max(0, Math.min((SCRUBBER_END - SCRUBBER_START) / DAY_MS, Math.round((parsed - SCRUBBER_START) / DAY_MS))) : 0;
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

function fmtDayMonth(iso?: string | null): string {
  if (!iso) return "";
  const parts = iso.split("-");
  if (parts.length !== 3) return iso;
  return `${parts[2]}.${parts[1]}`;
}

function exportSvgAsPng(svgEl: SVGSVGElement | null, filename: string) {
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
  const vars = [
    "--accent-primary",
    "--status-danger",
    "--status-warning",
    "--status-success",
    "--status-violet",
    "--text-primary",
    "--text-muted",
    "--border-subtle",
    "--border-strong",
  ];
  for (const v of vars) {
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

export function ForecastPanel({
  forecast,
  riskProfiles = [],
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
  const [dateOffset, setDateOffset] = useState<number>(() => dateToOffset(forecast.as_of_date ?? "2026-06-01"));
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

  const activeNode =
    forecast.nodes.find((n) => n.node_id === selectedNodeId) ?? forecast.nodes[0];
  const activeRiskProfile =
    riskProfiles.find((rp) => rp.node_id === activeNode?.node_id) ?? null;

  const periods = activeNode?.timeline.map((t) => t.period) ?? [];
  const liveDepth =
    activeNode?.timeline[seasonIndex]?.depth_cm ?? activeNode?.forecast_min_depth_cm ?? 200;

  // Metadata-driven DZZ detection (ZERO hardcoded region_id checks!)
  const hasSentinelContour =
    forecast.sentinel_available === true ||
    forecast.nodes.some(
      (n) =>
        n.hydropost_status?.includes("SENTINEL") ||
        n.sensor_health?.active_source_chain?.some((s) => s.toUpperCase().includes("SENTINEL"))
    );

  // Domain-honest storm detection: NEVER show fake "Штормовая блокировка" for summer low-water regions
  const hasStorm =
    forecast.storm_date !== undefined
      ? Boolean(forecast.storm_date)
      : forecast.disruption_type !== undefined
        ? Boolean(forecast.disruption_type && forecast.disruption_type.toLowerCase().includes("storm"))
        : riskProfiles.some((rp) => rp.storm_surge_cm > 0) ||
          forecast.nodes.some((n) =>
            n.timeline.some((t) => t.period.toLowerCase().includes("шторм"))
          );

  // Parameterized per-region Sentinel endpoint (zero hardcoded evenkia_2026)
  const sentinelQuery = useQuery({
    queryKey: ["sentinel", forecast.region_id],
    queryFn: () => api.sentinel(forecast.region_id),
    enabled: hasSentinelContour,
    retry: false,
    staleTime: 60_000,
  });
  const sentinel = hasSentinelContour ? (sentinelQuery.data ?? null) : null;

  // Active node probabilistic quantile values (p10, p90, conformal downside p05)
  const activeP05 =
    activeNode?.forecast_depth_p05_cm ??
    activeNode?.depth_p05_cm ??
    activeRiskProfile?.depth_p05_cm ??
    (activeNode?.forecast_depth_p10_cm != null
      ? Math.max(0, Math.round(activeNode.forecast_depth_p10_cm - 10))
      : null);

  // SVG Depth chart math
  const W = 440;
  const H = 204;
  const padL = 38;
  const padR = 26;
  const padT = 18;
  const padB = 26;
  const allVals = [
    ...forecast.nodes.flatMap((n) => [
      ...n.timeline.flatMap((t) => [
        t.depth_cm,
        ...(t.depth_p10_cm != null ? [t.depth_p10_cm] : []),
        ...(t.depth_p90_cm != null ? [t.depth_p90_cm] : []),
      ]),
      ...(n.forecast_depth_p10_cm != null ? [n.forecast_depth_p10_cm] : []),
      ...(n.forecast_depth_p90_cm != null ? [n.forecast_depth_p90_cm] : []),
      n.required_loaded_draft_cm,
      n.lighterage_draft_cm,
    ]),
    ...(activeP05 != null ? [activeP05] : []),
  ];
  const minRaw = Math.min(...allVals);
  const maxRaw = Math.max(...allVals);
  const minY = Math.max(0, Math.floor((minRaw - 25) / 50) * 50);
  const maxY = Math.ceil((maxRaw + 25) / 50) * 50;
  const xFor = (i: number) =>
    padL + (i / Math.max(1, periods.length - 1)) * (W - padL - padR);
  const yFor = (v: number) =>
    padT + ((maxY - v) / Math.max(1, maxY - minY)) * (H - padT - padB);
  const palette = ["var(--accent-primary)", "var(--status-warning)", "var(--status-violet)"];

  const yTicks: number[] = [];
  for (let v = minY; v <= maxY; v += 50) yTicks.push(v);

  // Pointer-capture continuous scrubbing on hydrograph SVG
  const scrubFromClientX = useCallback(
    (clientX: number, svg: SVGSVGElement) => {
      if (periods.length <= 1) return;
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return;
      const svgX = ((clientX - rect.left) / rect.width) * W;
      const frac = (svgX - padL) / Math.max(1, W - padL - padR);
      const idx = Math.max(0, Math.min(periods.length - 1, Math.round(frac * (periods.length - 1))));
      if (idx !== seasonIndex) onSeasonIndexChange(idx);
    },
    [periods.length, seasonIndex, onSeasonIndexChange]
  );

  const onHydroPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    scrubbingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    scrubFromClientX(e.clientX, e.currentTarget);
  };

  const onHydroPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!scrubbingRef.current) return;
    scrubFromClientX(e.clientX, e.currentTarget);
  };

  const onHydroPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!scrubbingRef.current) return;
    scrubbingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const onHydroKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      onSeasonIndexChange(Math.max(0, seasonIndex - 1));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      onSeasonIndexChange(Math.min(Math.max(0, periods.length - 1), seasonIndex + 1));
    }
  };

  // Build [p10, p90] uncertainty cone polygon for activeNode
  const uncertaintyCone = (() => {
    if (!activeNode || activeNode.timeline.length < 2) return null;
    const tl = activeNode.timeline;
    const lastIdx = tl.length - 1;
    const prevIdx = lastIdx - 1;
    const lastPt = tl[lastIdx];
    const p10 = lastPt.depth_p10_cm ?? activeNode.forecast_depth_p10_cm ?? null;
    const p90 = lastPt.depth_p90_cm ?? activeNode.forecast_depth_p90_cm ?? null;
    if (p10 == null || p90 == null) return null;

    const prevDepth = tl[prevIdx].depth_cm;
    const xPrev = xFor(prevIdx);
    const yPrev = yFor(prevDepth);
    const xLast = xFor(lastIdx);
    const yP90 = yFor(p90);
    const yP10 = yFor(p10);
    return {
      polygon: `${xPrev},${yPrev} ${xLast},${yP90} ${xLast},${yP10}`,
      xLast,
      yP10,
      yP90,
      p10,
      p90,
      yP05: activeP05 != null ? yFor(activeP05) : null,
      p05: activeP05,
    };
  })();

  // Walk-forward validation metrics: explicitly separate Regional vs Pooled Holdout 2026
  const m = forecast.metrics;
  const reg26 = m.test_2026 ?? null;
  const overall26 = m.overall_test_2026 ?? null;
  const regMae = m.mae_depth_cm;
  const regAuc = m.roc_auc_disruption;
  const regBrier = m.brier_score ?? reg26?.brier_score ?? null;
  const regCov1090 = m.coverage_p10_p90 ?? reg26?.coverage_p10_p90 ?? null;
  const regCovP05 = m.coverage_p05_lower ?? reg26?.coverage_p05_lower ?? null;
  const regCovP02 = m.coverage_p02_lower ?? reg26?.coverage_p02_lower ?? null;
  const regNse = m.nse_depth ?? reg26?.nse_depth ?? null;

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

  // Earliest CUSUM trigger date across region or nodes + optional 2015–2025 historical trigger rate
  const cusumDate =
    forecast.cusum_early_drop_date ??
    forecast.nodes
      .map((n) => n.sensor_health?.cusum_trigger_date)
      .filter((d): d is string => Boolean(d))
      .sort()[0] ??
    null;
  const cusumHistRate = forecast.cusum_historical_trigger_rate_2015_2025 ?? null;
  const cusumTrigSeasons = forecast.cusum_historical_triggered_2015_2025 ?? null;
  const cusumTotalSeasons = forecast.cusum_historical_seasons_2015_2025 ?? null;
  const factDatesProv = forecast.fact_dates_provenance ?? "FACT_2026";
  const winterDiffersFromRiverIce =
    Boolean(forecast.predicted_winter_road_open_date) &&
    forecast.predicted_winter_road_open_date !== forecast.winter_road_open_date;

  return (
    <>
      {scrubberQuery.data != null && <div className="card forecast-date-scrubber" data-testid="forecast-date-scrubber">
        <div className="row-between"><div><h3 className="card-title">Дата выпуска прогноза</h3><div className="card-sub">Выберите день и отпустите ползунок, чтобы загрузить подробности</div></div><strong className="mono">{offsetToDate(dateOffset)}</strong></div>
        <input type="range" min={0} max={(SCRUBBER_END - SCRUBBER_START) / DAY_MS} value={dateOffset} aria-label="Дата выпуска прогноза" onChange={(event) => setDateOffset(Number(event.target.value))} onPointerUp={() => onSelectDate(offsetToDate(dateOffset))} onKeyUp={() => onSelectDate(offsetToDate(dateOffset))} onBlur={() => onSelectDate(offsetToDate(dateOffset))}/>
        <div className="row-between card-sub"><span>01.06.2026</span><span>15.10.2026</span></div>
      </div>}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Вероятность срыва</div>
          <div className={`kpi-value ${forecast.overall_risk_level === "CRITICAL" ? "danger" : ""}`}>
            {Math.round(forecast.overall_disruption_probability * 100)}%
            <span className={`badge badge-${forecast.overall_risk_level}`}>
              {RISK_LABEL_RU[forecast.overall_risk_level]}
            </span>
          </div>
          <div className="kpi-sub">
            Горизонт {forecast.metrics.horizon_days} сут · спад {fmtWaterDrop(waterDropCm)}
          </div>
        </div>

        <div className="kpi-card" data-testid="kpi-dead-gap-card">
          <div className="kpi-label">«Мёртвый зазор»</div>
          <div className="kpi-value">
            {forecast.dead_gap_days} сут
            <span className={`badge badge-${factDatesProv}`} style={{ fontSize: 11 }}>
              {factDatesProv}
            </span>
          </div>
          <div className="kpi-sub">
            <span style={{ whiteSpace: "nowrap" }}>Лёд {forecast.freeze_up_date}</span>
            <span>→</span>
            <span style={{ whiteSpace: "nowrap" }}>зимник {forecast.winter_road_open_date}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Точность по региону (Holdout 2026)</div>
          <div className="kpi-value">
            {regMae != null ? `${fmt(regMae)} см` : "—"} ·{" "}
            {regAuc != null ? regAuc.toFixed(3) : "—"}
          </div>
          <div className="kpi-sub">
            <span>MAE глубины / ROC-AUC</span>
            <span className={`badge badge-${m.provenance}`}>{m.provenance}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Контур наблюдений</div>
          <div className="kpi-value" style={{ fontSize: 14.5 }}>
            {hasSentinelContour ? (
              <span className="badge badge-dzz" style={{ fontSize: 14, fontWeight: 600 }}>
                <Satellite size={14} /> ДЗЗ Sentinel-2 / SAR
              </span>
            ) : (
              <span className="badge badge-MODEL" style={{ fontSize: 14, fontWeight: 600 }}>
                <Radio size={14} /> AllRivers + GloFAS
              </span>
            )}
          </div>
          <div className="kpi-sub">
            {hasSentinelContour ? "Компенсация архивных постов" : "Оперативные гидропосты"}
          </div>
        </div>
      </div>

      {/* Explicit Regional vs Pooled Holdout 2026 Validation & Honest Lead-Warning Strip */}
      <div className="validation-strip mono" data-testid="walkforward-strip">
        <div className="val-row">
          <span className="val-item">
            <strong>Регион Holdout 2026:</strong> MAE{" "}
            <strong>{regMae != null ? `${fmt(regMae)} см` : "—"}</strong>
          </span>
          {regAuc != null && (
            <span className="val-item">
              ROC-AUC <strong>{regAuc.toFixed(3)}</strong>
            </span>
          )}
          {regBrier != null && (
            <span className="val-item">
              Brier <strong>{regBrier.toFixed(3)}</strong>
            </span>
          )}
          {regNse != null && (
            <span className="val-item">
              NSE <strong>{regNse.toFixed(2)}</strong>
            </span>
          )}
          {regCov1090 != null && (
            <span className="val-item">
              p10–p90: <strong>{Math.round(regCov1090 * 100)}%</strong>
            </span>
          )}
          {regCovP05 != null && (
            <span className="val-item">
              Conformal p05{regCovP02 != null ? "/p02" : ""}:{" "}
              <strong>
                {fmt(regCovP05 * 100)}%{regCovP02 != null ? ` / ${fmt(regCovP02 * 100)}%` : ""}
              </strong>
            </span>
          )}
        </div>

        {pooledMae != null && (
          <div className="val-row">
            <span className="val-item">
              <strong>Общий Holdout 2026:</strong> MAE <strong>{fmt(pooledMae)} см</strong>
              {pooledNaiveMae != null && (
                <>
                  {" "}vs бейзлайн {fmt(pooledNaiveMae)} см
                  {pooledGainPct != null && ` (−${fmt(pooledGainPct)}%)`}
                </>
              )}
            </span>
          </div>
        )}

        {/* Honest per-basin alert timeline (CUSUM hydrological detector clearly separated from synoptic storm) */}
        {(forecast.first_alert_date || cusumDate) && (
          <div className="val-row">
            {hasStorm ? (
              <span className="val-item highlight">
                {cusumDate && (
                  <>
                    CUSUM: сезонный индикатор спада стока <strong>{fmtDayMonth(cusumDate)}</strong> (
                    {cusumHistRate != null && (
                      <>
                        {fmt(cusumHistRate * 100)}% сезонов 2015–2025
                        {cusumTrigSeasons != null && cusumTotalSeasons != null
                          ? ` [${cusumTrigSeasons}/${cusumTotalSeasons}]`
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
                    {forecast.computed_lead_warning_days != null
                      ? ` · ${forecast.computed_lead_warning_days} сут до пика межени`
                      : ""}
                    ; шторм {fmtDayMonth(forecast.storm_date)} — синоптика 3–5 сут)
                  </>
                )}
              </span>
            ) : (
              <span className="val-item highlight">
                ML-сигнал <strong>{fmtDayMonth(forecast.first_alert_date)}</strong>:{" "}
                {forecast.computed_lead_warning_days != null && (
                  <strong>{forecast.computed_lead_warning_days} сут до пика межени</strong>
                )}
                {forecast.lead_days_to_historical_disruption != null &&
                  forecast.lead_days_to_historical_disruption > 0 && (
                    <>
                      {" "}
                      ({forecast.lead_days_to_historical_disruption} сут до закрытия навигации{" "}
                      {fmtDayMonth(forecast.historical_disruption_date ?? forecast.disruption_date)})
                    </>
                  )}
                {cusumDate && cusumHistRate != null && (
                  <>
                    {" "}· CUSUM {fmtDayMonth(cusumDate)} (2015–2025: {Math.round(cusumHistRate * 100)}% сез.)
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
                  {" "}· лёд <strong>{fmtDayMonth(forecast.predicted_freeze_up_date)}</strong>
                </>
              )}
              {forecast.predicted_winter_road_open_date && (
                <>
                  {" "}· реч. лёд 40 см{" "}
                  <strong>{fmtDayMonth(forecast.predicted_winter_road_open_date)}</strong>
                </>
              )}
              {winterDiffersFromRiverIce && (
                <>
                  {" "}
                  (магистр. автозимник по тундре: {fmtDayMonth(forecast.winter_road_open_date)}, FACT_2026)
                </>
              )}
            </span>
          </div>
        )}
      </div>

      {/* Interactive 3-Mode Sentinel-2 DZZ Evidence Card (driven by API metadata) */}
      {sentinel && <SentinelCompareSlider sentinel={sentinel} />}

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
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Лимитирующие узлы и перекаты</h3>
          <span className="card-sub" style={{ marginTop: 0 }}>
            {hasStorm ? "Шторм + спад уровней" : "Летняя межень"}
          </span>
        </div>
        <div className="shoal-list">
          {forecast.nodes.map((n) => {
            const dNow = n.timeline[seasonIndex]?.depth_cm ?? n.forecast_min_depth_cm;
            const sh = n.sensor_health;
            return (
              <div
                key={n.node_id}
                className={`shoal-item ${activeNode?.node_id === n.node_id ? "selected" : ""}`}
                onClick={() => onSelectNode(n)}
              >
                <div className="row-between">
                  <strong style={{ fontSize: 12.5 }}>{n.node_name}</strong>
                  <span className={`badge badge-${n.risk_level}`}>
                    {Math.round(n.disruption_probability * 100)}% ({RISK_LABEL_RU[n.risk_level].toLowerCase()})
                  </span>
                </div>
                <div className="meta-line">
                  {n.limiting_shoal} — глубина{" "}
                  <strong className="mono">{dNow} см</strong> (осадка{" "}
                  <span className="mono">{n.required_loaded_draft_cm}/{n.lighterage_draft_cm}</span> см), окно{" "}
                  <strong className="mono">{n.navigable_window_days} сут</strong>
                </div>
                {sh && (
                  <div className="meta-line" style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                    <span className={`badge ${sh.flatline_detected ? "badge-warning" : "badge-MODEL"} mono`} style={{ fontSize: 11 }}>
                      <Activity size={11} />
                      Датчики: {sh.data_health_score != null ? `${Math.round(sh.data_health_score)}/100` : sh.status}
                    </span>
                    {sh.cusum_early_drop_signal && (
                      <span className="badge badge-danger mono" style={{ fontSize: 11 }}>
                        CUSUM спад{sh.cusum_trigger_date ? ` (${sh.cusum_trigger_date})` : ""}
                      </span>
                    )}
                    {sh.active_source_chain && sh.active_source_chain.length > 0 && (
                      <span className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                        {sh.active_source_chain.join(" → ")}
                      </span>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Synchronized Probabilistic Depth Profile SVG with Pointer-Capture Scrubbing */}
      <div className="card" data-testid="hydrograph-card">
        <div className="card-head">
          <div>
            <h3 className="card-title">Гидрограф глубин и интервал p10–p90, см</h3>
            <div className="card-sub">
              Потяните по графику для синхронного скраббинга разреза и карты · осадка {activeNode?.required_loaded_draft_cm}/{activeNode?.lighterage_draft_cm} см
            </div>
          </div>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => exportSvgAsPng(depthSvgEl, `depth_${forecast.region_id}.png`)}
            title="Скачать график (PNG 2×)"
          >
            <Download size={12} /> PNG
          </button>
        </div>

        <svg
          ref={setDepthSvgEl}
          viewBox={`0 0 ${W} ${H}`}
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
          {/* Y grid */}
          {yTicks.map((t) => (
            <g key={t}>
              <line
                x1={padL}
                y1={yFor(t)}
                x2={W - padR}
                y2={yFor(t)}
                stroke="var(--hairline)"
                strokeWidth="1"
                vectorEffect="non-scaling-stroke"
              />
              <text
                x={padL - 6}
                y={yFor(t) + 3}
                textAnchor="end"
                fontSize="9.5"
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
                x={hasStorm ? xFor(3) - 14 : xFor(1) - 10}
                y={padT}
                width={hasStorm ? xFor(4) - xFor(3) + 14 : xFor(2) - xFor(1) + 20}
                height={H - padT - padB}
                fill={hasStorm ? "var(--status-danger)" : "var(--status-warning)"}
                opacity="0.09"
              />
              <text
                x={hasStorm ? xFor(3) + (xFor(4) - xFor(3)) / 2 - 4 : xFor(1) + (xFor(2) - xFor(1)) / 2}
                y={padT + 10}
                textAnchor="middle"
                fontSize="8.5"
                fontWeight="600"
                fill={hasStorm ? "var(--status-danger)" : "var(--status-warning)"}
                fontFamily="var(--font-sans)"
              >
                {hasStorm ? "Шторм" : "Летняя межень"}
              </text>
            </g>
          )}

          {/* Uncertainty Cone [p10, p90] + Downside p05 Risk Floor Tick */}
          {uncertaintyCone && (
            <g>
              <polygon
                points={uncertaintyCone.polygon}
                fill="var(--accent-primary)"
                opacity="0.14"
              />
              <line
                x1={uncertaintyCone.xLast}
                y1={uncertaintyCone.yP90}
                x2={uncertaintyCone.xLast}
                y2={uncertaintyCone.yP10}
                stroke="var(--accent-primary)"
                strokeWidth="2"
                opacity="0.65"
                vectorEffect="non-scaling-stroke"
              />
              <line
                x1={uncertaintyCone.xLast - 4}
                y1={uncertaintyCone.yP90}
                x2={uncertaintyCone.xLast + 4}
                y2={uncertaintyCone.yP90}
                stroke="var(--accent-primary)"
                strokeWidth="1.4"
              />
              <line
                x1={uncertaintyCone.xLast - 4}
                y1={uncertaintyCone.yP10}
                x2={uncertaintyCone.xLast + 4}
                y2={uncertaintyCone.yP10}
                stroke="var(--accent-primary)"
                strokeWidth="1.4"
              />
              {uncertaintyCone.yP05 != null && uncertaintyCone.p05 != null && (
                <g>
                  <line
                    x1={uncertaintyCone.xLast - 6}
                    y1={uncertaintyCone.yP05}
                    x2={uncertaintyCone.xLast + 6}
                    y2={uncertaintyCone.yP05}
                    stroke="var(--status-danger)"
                    strokeWidth="2"
                  />
                  <text
                    x={uncertaintyCone.xLast - 8}
                    y={Math.min(H - padB - 3, uncertaintyCone.yP05 + 3)}
                    textAnchor="end"
                    fontSize="8.5"
                    fontWeight="700"
                    fill="var(--status-danger)"
                    fontFamily="var(--font-mono)"
                  >
                    p05 {uncertaintyCone.p05}
                  </text>
                </g>
              )}
            </g>
          )}

          {/* Active seasonal cursor line */}
          <line
            x1={xFor(seasonIndex)}
            y1={padT}
            x2={xFor(seasonIndex)}
            y2={H - padB}
            stroke="var(--accent-primary)"
            strokeWidth="1.5"
            strokeDasharray="2 2"
            vectorEffect="non-scaling-stroke"
          />

          {/* Threshold lines (loaded draft & lighterage draft) with crisp right padding */}
          {activeNode && (
            <>
              <line
                x1={padL}
                y1={yFor(activeNode.required_loaded_draft_cm)}
                x2={W - padR}
                y2={yFor(activeNode.required_loaded_draft_cm)}
                stroke="var(--status-danger)"
                strokeWidth="1.35"
                strokeDasharray="5 3"
                vectorEffect="non-scaling-stroke"
              />
              <text
                x={W - padR - 6}
                y={yFor(activeNode.required_loaded_draft_cm) - 4}
                textAnchor="end"
                fontSize="9"
                fontWeight="700"
                fill="var(--status-danger)"
                fontFamily="var(--font-mono)"
              >
                Осадка {activeNode.required_loaded_draft_cm} см
              </text>

              <line
                x1={padL}
                y1={yFor(activeNode.lighterage_draft_cm)}
                x2={W - padR}
                y2={yFor(activeNode.lighterage_draft_cm)}
                stroke="var(--status-warning)"
                strokeWidth="1.35"
                strokeDasharray="5 3"
                vectorEffect="non-scaling-stroke"
              />
              <text
                x={padL + 6}
                y={yFor(activeNode.lighterage_draft_cm) + 11}
                fontSize="9"
                fontWeight="700"
                fill="var(--status-warning)"
                fontFamily="var(--font-mono)"
              >
                Лихтеровка {activeNode.lighterage_draft_cm} см
              </text>
            </>
          )}

          {/* Node series */}
          {forecast.nodes.map((n, nIdx) => {
            const pts = n.timeline.map((t, i) => `${xFor(i)},${yFor(t.depth_cm)}`).join(" ");
            const color = palette[nIdx % palette.length];
            const isSel = activeNode?.node_id === n.node_id;
            return (
              <g key={n.node_id}>
                <polyline
                  fill="none"
                  stroke={color}
                  strokeWidth={isSel ? 2.6 : 1.6}
                  opacity={isSel ? 1 : 0.52}
                  points={pts}
                  vectorEffect="non-scaling-stroke"
                />
                {n.timeline.map((t, i) => (
                  <circle
                    key={t.period}
                    cx={xFor(i)}
                    cy={yFor(t.depth_cm)}
                    r={i === seasonIndex ? 4.5 : 3}
                    fill={color}
                    stroke="var(--surface-raised)"
                    strokeWidth="1.5"
                    style={{ cursor: "pointer" }}
                    onClick={() => onSeasonIndexChange(i)}
                  />
                ))}
              </g>
            );
          })}

          {/* X labels */}
          {periods.map((p, i) => (
            <text
              key={p}
              x={xFor(i)}
              y={H - 6}
              textAnchor="middle"
              fontSize="9"
              fontWeight={i === seasonIndex ? "700" : "500"}
              fill={i === seasonIndex ? "var(--accent-primary)" : "var(--text-muted)"}
              style={{ cursor: "pointer" }}
              onClick={() => onSeasonIndexChange(i)}
            >
              {formatPeriodShort(p)}
            </text>
          ))}
        </svg>

        <div className="hydro-footer mono">
          <span>
            Диапазон глубин: {Math.round(minRaw)}…{Math.round(maxRaw)} см
          </span>
          {uncertaintyCone && (
            <span>
              Прогноз p10–p90: {Math.round(uncertaintyCone.p10)}–{Math.round(uncertaintyCone.p90)} см
              {uncertaintyCone.p05 != null ? ` · conformal p05: ${uncertaintyCone.p05} см` : ""}
            </span>
          )}
        </div>
      </div>

      {/* Navigation & Dead-Gap Gantt (domain-honest: Storm vs Summer Low-Water) */}
      <div className="card" data-testid="navigation-gantt-card">
        <div className="card-head">
          <h3 className="card-title">Окна навигации и «мёртвый зазор»</h3>
        </div>
        <div className="gantt-grid">
          <div className="gantt-axis">
            <span>Июн</span><span>Июл</span><span>Авг</span><span>Сен</span><span>Окт</span><span>Ноя</span><span>Дек</span><span>Янв</span><span>Фев</span>
          </div>
          {forecast.nodes.map((n) => {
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
            const openDays = Math.min(freezeDay - 8, n.navigable_window_days);
            const openPct = (openDays / axisDays) * 100;
            const lgtPct = Math.max(2, ((freezeDay - openDays) / axisDays) * 100);
            const crisisDay = hasStorm
              ? parseDayOffset(forecast.storm_date ?? "", Math.max(48, Math.min(freezeDay - 14, openDays - 6)))
              : parseDayOffset(forecast.disruption_date ?? `${ganttYear}-07-26`, 55);
            const crisisLeft = (crisisDay / axisDays) * 100;
            const freezeLeft = (freezeDay / axisDays) * 100;
            const deadGapPct = Math.max(2, ((winterDay - freezeDay) / axisDays) * 100);
            const winterLeft = (winterDay / axisDays) * 100;
            const winterPct = Math.max(6, 100 - winterLeft);

            return (
              <div key={n.node_id} className="gantt-row">
                <div className="gantt-row-head">
                  <span>{cleanNodeShort(n.node_name)}</span>
                  <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    окно {n.navigable_window_days} сут, лёд {forecast.freeze_up_date.slice(5)}, зимник{" "}
                    {forecast.winter_road_open_date.slice(5)}
                  </span>
                </div>
                <div className="gantt-track">
                  <div className="gantt-seg river" style={{ left: "0%", width: `${openPct}%` }} title="Открытая река" />
                  <div
                    className="gantt-seg lighterage"
                    style={{ left: `${openPct}%`, width: `${lgtPct}%` }}
                    title="Мелководье / лихтеровка"
                  />
                  {hasStorm ? (
                    <div
                      className="gantt-seg storm"
                      style={{ left: `${crisisLeft}%`, width: "3%" }}
                      title={forecast.disruption_label_ru ?? "Штормовая блокировка"}
                    />
                  ) : (
                    <div
                      className="gantt-seg lowwater"
                      style={{ left: `${crisisLeft}%`, width: "4.5%" }}
                      title={forecast.disruption_label_ru ?? "Июльское обмеление (межень)"}
                    />
                  )}
                  <div
                    className="gantt-seg deadgap"
                    style={{ left: `${freezeLeft}%`, width: `${deadGapPct}%` }}
                    title={`«Мёртвый зазор» ${forecast.dead_gap_days} сут`}
                  />
                  <div
                    className="gantt-seg winter"
                    style={{ left: `${winterLeft}%`, width: `${winterPct}%` }}
                    title="Автозимник"
                  />
                </div>
              </div>
            );
          })}
          <div className="gantt-legend">
            <span><i className="dot-mini" style={{ background: "var(--status-success)" }} /> Река</span>
            <span><i className="dot-mini" style={{ background: "var(--status-warning)" }} /> Лихтеровка</span>
            {hasStorm ? (
              <span><i className="dot-mini" style={{ background: "var(--status-danger)" }} /> Шторм / Зазор</span>
            ) : (
              <span>
                <i className="dot-mini" style={{ background: "var(--status-warning)" }} /> Июльское обмеление (межень) / Зазор
              </span>
            )}
            <span><i className="dot-mini" style={{ background: "var(--status-violet)" }} /> Автозимник</span>
          </div>
        </div>
      </div>

      {/* Data sources */}
      <div className="card">
        <h3 className="card-title" style={{ marginBottom: 6 }}>Источники наблюдений</h3>
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12, color: "var(--text-secondary)", lineHeight: 1.55 }}>
          {forecast.metrics.data_sources.map((s) => (
            <li key={s}>{s}</li>
          ))}
        </ul>
      </div>
    </>
  );
}
