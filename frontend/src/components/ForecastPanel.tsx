import { useState } from "react";
import { Calendar, Download, MapPin, Radio, Satellite, TrendingDown } from "lucide-react";
import {
  cleanNodeShort,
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
  const activeNode =
    forecast.nodes.find((n) => n.node_id === selectedNodeId) ?? forecast.nodes[0];
  const periods = activeNode?.timeline.map((t) => t.period) ?? [];
  const liveDepth = activeNode?.timeline[seasonIndex]?.depth_cm ?? activeNode?.forecast_min_depth_cm ?? 200;
  const isEvenkia = forecast.region_id === "evenkia_2026";

  // SVG Depth chart math
  const W = 440;
  const H = 195;
  const padL = 36;
  const padR = 14;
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
            Горизонт {forecast.metrics.horizon_days} сут · спад −{waterDropCm} см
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
            {forecast.metrics.mae_depth_cm} см · {forecast.metrics.roc_auc_disruption}
          </div>
          <div className="kpi-sub">MAE глубины / ROC-AUC срыва</div>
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

      {/* Engineering Cross-Section SVG (innoglobal signature) */}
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
          <div>
            <h3 className="card-title">
              <MapPin size={15} /> Лимитирующие узлы и перекаты
            </h3>
            <div className="card-sub">Выберите перекат для фокусировки карты и разреза осадки</div>
          </div>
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
                    {Math.round(n.disruption_probability * 100)}% · {RISK_LABEL_RU[n.risk_level]}
                  </span>
                </div>
                <div className="meta-line">
                  Перекат: <strong>{n.limiting_shoal}</strong> · Глубина:{" "}
                  <strong className="mono">{dNow} см</strong> (осадка{" "}
                  <span className="mono">{n.required_loaded_draft_cm}/{n.lighterage_draft_cm}</span> см) · Окно:{" "}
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
            <h3 className="card-title">
              <TrendingDown size={15} /> Кривая уровня воды по периодам
            </h3>
            <div className="card-sub">
              Пороги осадки в грузу ({activeNode?.required_loaded_draft_cm} см) и лихтеровки ({activeNode?.lighterage_draft_cm} см)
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
              <line x1={padL} y1={yFor(t)} x2={W - padR} y2={yFor(t)} stroke="var(--border-subtle)" strokeDasharray="3 3" />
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
              fontSize="9.5"
              fontWeight={i === seasonIndex ? "700" : "500"}
              fill={i === seasonIndex ? "var(--accent-primary)" : "var(--text-muted)"}
              style={{ cursor: "pointer" }}
              onClick={() => onSeasonIndexChange(i)}
            >
              {p.replace(" (нач.)", "").replace(" (шторм)", " ⚡").replace(" (лёд)", "")}
            </text>
          ))}
        </svg>
      </div>

      {/* Custom Navigation & Dead-Gap Gantt (GoatWhistle WinterCalendar pattern) */}
      <div className="card">
        <div className="card-head">
          <div>
            <h3 className="card-title">
              <Calendar size={15} /> Календарь окон навигации и «мёртвого зазора»
            </h3>
            <div className="card-sub">Окна прохода по реке, мелководье, шторм, ледостав и автозимник</div>
          </div>
        </div>
        <div className="gantt-grid">
          <div className="gantt-axis">
            <span>Июн</span><span>Июл</span><span>Авг</span><span>Сен</span><span>Окт</span><span>Ноя</span><span>Дек</span><span>Янв</span><span>Фев</span>
          </div>
          {forecast.nodes.map((n) => {
            const totalDays = 290;
            const openPct = (Math.min(82, n.navigable_window_days) / totalDays) * 100;
            const lgtEnd = Math.min(122, n.navigable_window_days + 28);
            const lgtPct = Math.max(3, ((lgtEnd - Math.min(82, n.navigable_window_days)) / totalDays) * 100);
            const stormLeft = (Math.max(48, Math.min(82, n.navigable_window_days) - 6) / totalDays) * 100;
            const freezeLeft = (122 / totalDays) * 100;
            const deadGapPct = (forecast.dead_gap_days / totalDays) * 100;
            const winterLeft = freezeLeft + deadGapPct;
            const winterPct = Math.max(8, 100 - winterLeft);

            return (
              <div key={n.node_id} className="gantt-row">
                <div className="gantt-row-head">
                  <span>{cleanNodeShort(n.node_name)}</span>
                  <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    окно {n.navigable_window_days} сут · зазор {forecast.dead_gap_days} сут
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
