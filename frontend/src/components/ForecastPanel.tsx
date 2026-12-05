import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Download, ImageOff, Radio, Satellite } from "lucide-react";
import {
  api,
  cleanNodeShort,
  fmt,
  fmt2,
  fmtSigned,
  formatPeriodShort,
  type ForecastNode,
  type RegionForecast,
  RISK_LABEL_RU,
} from "../api/client";
import { DraftCrossSection } from "./DraftCrossSection";

interface ForecastPanelProps {
  forecast: RegionForecast;
  selectedNodeId: string | null;
  onSelectNode: (node: ForecastNode) => void;
  seasonIndex: number;
  onSeasonIndexChange: (idx: number) => void;
  waterDropCm: number;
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

  // Inline computed CSS variables for crisp standalone export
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
  selectedNodeId,
  onSelectNode,
  seasonIndex,
  onSeasonIndexChange,
  waterDropCm,
}: ForecastPanelProps) {
  const [depthSvgEl, setDepthSvgEl] = useState<SVGSVGElement | null>(null);
  const [sentinelImgErr, setSentinelImgErr] = useState(false);
  const activeNode =
    forecast.nodes.find((n) => n.node_id === selectedNodeId) ?? forecast.nodes[0];
  const periods = activeNode?.timeline.map((t) => t.period) ?? [];
  const liveDepth = activeNode?.timeline[seasonIndex]?.depth_cm ?? activeNode?.forecast_min_depth_cm ?? 200;
  const isEvenkia = forecast.region_id === "evenkia_2026";

  const sentinelQuery = useQuery({
    queryKey: ["sentinel", "evenkia_2026"],
    queryFn: () => api.sentinelEvenkia(),
    enabled: isEvenkia,
    retry: false,
    staleTime: 60_000,
  });
  const sentinel = isEvenkia ? (sentinelQuery.data ?? null) : null;

  useEffect(() => {
    setSentinelImgErr(false);
  }, [sentinel?.asset_image]);

  // SVG Depth chart math
  const W = 440;
  const H = 195;
  const padL = 36;
  const padR = 26;
  const padT = 18;
  const padB = 26;
  const allVals = forecast.nodes.flatMap((n) => [
    ...n.timeline.map((t) => t.depth_cm),
    n.required_loaded_draft_cm,
    n.lighterage_draft_cm,
  ]);
  const minY = Math.max(40, Math.floor((Math.min(...allVals) - 25) / 50) * 50);
  const maxY = Math.ceil((Math.max(...allVals) + 25) / 50) * 50;
  const xFor = (i: number) =>
    padL + (i / Math.max(1, periods.length - 1)) * (W - padL - padR);
  const yFor = (v: number) =>
    padT + ((maxY - v) / Math.max(1, maxY - minY)) * (H - padT - padB);
  const palette = ["var(--accent-primary)", "var(--status-warning)", "var(--status-violet)"];

  const yTicks: number[] = [];
  for (let v = minY; v <= maxY; v += 50) yTicks.push(v);

  return (
    <>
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
            Горизонт {forecast.metrics.horizon_days} сут, спад −{waterDropCm} см
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">«Мёртвый зазор»</div>
          <div className="kpi-value">{forecast.dead_gap_days} сут</div>
          <div className="kpi-sub">
            <span style={{ whiteSpace: "nowrap" }}>Лёд {forecast.freeze_up_date}</span>
            <span>→</span>
            <span style={{ whiteSpace: "nowrap" }}>зимник {forecast.winter_road_open_date}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Точность модели</div>
          <div className="kpi-value">
            {forecast.metrics.mae_depth_cm != null ? `${fmt(forecast.metrics.mae_depth_cm)} см` : "—"} ·{" "}
            {forecast.metrics.roc_auc_disruption != null ? forecast.metrics.roc_auc_disruption.toFixed(3) : "—"}
          </div>
          <div className="kpi-sub">
            <span>MAE глубины / ROC-AUC</span>
            <span className={`badge badge-${forecast.metrics.provenance}`}>{forecast.metrics.provenance}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Контур наблюдений</div>
          <div className="kpi-value" style={{ fontSize: 14.5 }}>
            {isEvenkia ? (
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
            {isEvenkia ? "Компенсация архивных постов" : "Оперативные гидропосты"}
          </div>
        </div>
      </div>

      {/* Sentinel-2 DZZ Evidence Card for Evenkia / Lower Tunguska */}
      {sentinel && (
        <div className="card sentinel-card" data-testid="sentinel-evenkia-card">
          <div className="card-head">
            <div>
              <h3 className="card-title">
                <Satellite size={15} style={{ flexShrink: 0 }} /> ДЗЗ Sentinel-2: Нижняя Тунгуска
              </h3>
              <div className="card-sub">
                {sentinel.location} · {sentinel.source}
              </div>
            </div>
            <span className="badge badge-FACT_SENTINEL2_STAC mono">{sentinel.provenance}</span>
          </div>

          <div className="sentinel-img-wrap">
            {!sentinelImgErr ? (
              <img
                src={sentinel.asset_image}
                alt={`Sentinel-2 L2A сравнение русла: ${sentinel.location}`}
                className="sentinel-img"
                loading="eager"
                onError={() => setSentinelImgErr(true)}
              />
            ) : (
              <div className="sentinel-img-fallback">
                <ImageOff size={18} />
                <span>Снимок сравнения временно недоступен</span>
              </div>
            )}
          </div>

          <div className="sentinel-delta-grid">
            <div className="sentinel-delta-cell">
              <span className="sentinel-delta-label">Площадь воды</span>
              <strong
                className={`mono sentinel-delta-val ${
                  sentinel.delta.water_area_change_pct < 0 ? "danger" : "ok"
                }`}
              >
                {fmtSigned(sentinel.delta.water_area_change_pct)}%
              </strong>
            </div>
            <div className="sentinel-delta-cell">
              <span className="sentinel-delta-label">Ширина русла</span>
              <strong
                className={`mono sentinel-delta-val ${
                  sentinel.delta.width_change_pct < 0 ? "danger" : "ok"
                }`}
              >
                {fmtSigned(sentinel.delta.width_change_pct)}%
              </strong>
            </div>
            <div className="sentinel-delta-cell">
              <span className="sentinel-delta-label">Интервал сцен</span>
              <strong className="mono sentinel-delta-val">{sentinel.delta.days_between} сут</strong>
            </div>
          </div>

          <div className="sentinel-scenes-grid">
            {[
              { key: "high", scene: sentinel.high_water, tone: "high" },
              { key: "low", scene: sentinel.low_water, tone: "low" },
            ].map(({ key, scene, tone }) => (
              <div key={key} className="sentinel-scene-box">
                <div className="row-between">
                  <span className={`sentinel-phase ${tone}`}>{scene.phase}</span>
                  <strong className="mono" style={{ fontSize: 11.5 }}>
                    {scene.date}
                  </strong>
                </div>
                <div className="sentinel-scene-metrics mono">
                  Облачность {fmt2(scene.cloud_cover_pct)}% · вода {fmt2(scene.water_pixel_ratio * 100)}% · шир.{" "}
                  {fmt(scene.water_width_proxy_m)} м
                </div>
                <div className="sentinel-stac mono" title={scene.stac_id}>
                  {scene.stac_id}
                </div>
              </div>
            ))}
          </div>

          {sentinel.delta.summary_ru && <div className="sentinel-summary">{sentinel.delta.summary_ru}</div>}
          <div className="meta-line">
            <strong>Методика:</strong> {sentinel.methodology}
          </div>
        </div>
      )}

      {/* Engineering Cross-Section SVG */}
      {activeNode && (
        <DraftCrossSection
          node={activeNode}
          liveDepthCm={liveDepth}
          periodLabel={periods[seasonIndex] ?? "прогноз"}
        />
      )}

      {/* Priority Limiting Shoals */}
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Лимитирующие узлы и перекаты</h3>
        </div>
        <div className="shoal-list">
          {forecast.nodes.map((n) => {
            const dNow = n.timeline[seasonIndex]?.depth_cm ?? n.forecast_min_depth_cm;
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
              </div>
            );
          })}
        </div>
      </div>

      {/* Synchronized Depth Profile SVG with Draft MarkLines */}
      <div className="card">
        <div className="card-head">
          <div>
            <h3 className="card-title">Уровень воды по периодам, см</h3>
            <div className="card-sub">
              Пороги осадки: {activeNode?.required_loaded_draft_cm} см (в грузу) и {activeNode?.lighterage_draft_cm} см (лихтеровка)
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
          style={{ width: "100%", height: "auto", display: "block" }}
        >
          {/* Y grid */}
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={padL} y1={yFor(t)} x2={W - padR} y2={yFor(t)} stroke="var(--hairline)" strokeWidth="1" />
              <text x={padL - 6} y={yFor(t) + 3} textAnchor="end" fontSize="9.5" fill="var(--text-muted)" fontFamily="var(--font-mono)">
                {t}
              </text>
            </g>
          ))}

          {/* Storm highlight zone */}
          {periods.length >= 5 && (
            <rect
              x={xFor(3) - 14}
              y={padT}
              width={xFor(4) - xFor(3) + 14}
              height={H - padT - padB}
              fill="var(--status-danger)"
              opacity="0.08"
            />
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
          />

          {/* Threshold lines (loaded draft & lighterage draft) */}
          {activeNode && (
            <>
              <line
                x1={padL}
                y1={yFor(activeNode.required_loaded_draft_cm)}
                x2={W - padR}
                y2={yFor(activeNode.required_loaded_draft_cm)}
                stroke="var(--status-danger)"
                strokeWidth="1.4"
                strokeDasharray="5 3"
              />
              <text
                x={W - padR - 2}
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
                strokeWidth="1.4"
                strokeDasharray="5 3"
              />
              <text
                x={padL + 4}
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
                  strokeWidth={isSel ? 2.8 : 1.7}
                  opacity={isSel ? 1 : 0.55}
                  points={pts}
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
      </div>

      {/* Navigation & Dead-Gap Gantt */}
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Окна навигации и «мёртвый зазор»</h3>
        </div>
        <div className="gantt-grid">
          <div className="gantt-axis">
            <span>Июн</span><span>Июл</span><span>Авг</span><span>Сен</span><span>Окт</span><span>Ноя</span><span>Дек</span><span>Янв</span><span>Фев</span>
          </div>
          {forecast.nodes.map((n) => {
            // Accurate calendar axis: 2026-06-01 -> 2027-03-01 (273 days across Июн..Фев)
            const axisStartMs = Date.UTC(2026, 5, 1);
            const axisDays = 273;
            const parseDayOffset = (iso: string, fallback: number) => {
              const parts = iso.split("-").map(Number);
              if (parts.length !== 3 || parts.some(Number.isNaN)) return fallback;
              const ms = Date.UTC(parts[0], parts[1] - 1, parts[2]);
              return Math.max(0, Math.min(axisDays, (ms - axisStartMs) / 86_400_000));
            };
            const freezeDay = parseDayOffset(forecast.freeze_up_date, 124);
            const winterDay = parseDayOffset(forecast.winter_road_open_date, freezeDay + forecast.dead_gap_days);
            const openDays = Math.min(freezeDay - 8, n.navigable_window_days);
            const openPct = (openDays / axisDays) * 100;
            const lgtPct = Math.max(2, ((freezeDay - openDays) / axisDays) * 100);
            const stormLeft = (Math.max(48, Math.min(freezeDay - 14, openDays - 6)) / axisDays) * 100;
            const freezeLeft = (freezeDay / axisDays) * 100;
            const deadGapPct = Math.max(2, ((winterDay - freezeDay) / axisDays) * 100);
            const winterLeft = (winterDay / axisDays) * 100;
            const winterPct = Math.max(6, 100 - winterLeft);

            return (
              <div key={n.node_id} className="gantt-row">
                <div className="gantt-row-head">
                  <span>{cleanNodeShort(n.node_name)}</span>
                  <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    окно {n.navigable_window_days} сут, лёд {forecast.freeze_up_date.slice(5)}, зимник {forecast.winter_road_open_date.slice(5)}
                  </span>
                </div>
                <div className="gantt-track">
                  <div className="gantt-seg river" style={{ left: "0%", width: `${openPct}%` }} title="Открытая река" />
                  <div className="gantt-seg lighterage" style={{ left: `${openPct}%`, width: `${lgtPct}%` }} title="Мелководье / лихтеровка" />
                  <div className="gantt-seg storm" style={{ left: `${stormLeft}%`, width: "3%" }} title="Штормовая блокировка" />
                  <div className="gantt-seg deadgap" style={{ left: `${freezeLeft}%`, width: `${deadGapPct}%` }} title={`«Мёртвый зазор» ${forecast.dead_gap_days} сут`} />
                  <div className="gantt-seg winter" style={{ left: `${winterLeft}%`, width: `${winterPct}%` }} title="Автозимник" />
                </div>
              </div>
            );
          })}
          <div className="gantt-legend">
            <span><i className="dot-mini" style={{ background: "var(--status-success)" }} /> Река</span>
            <span><i className="dot-mini" style={{ background: "var(--status-warning)" }} /> Лихтеровка</span>
            <span><i className="dot-mini" style={{ background: "var(--status-danger)" }} /> Шторм / Зазор</span>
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
