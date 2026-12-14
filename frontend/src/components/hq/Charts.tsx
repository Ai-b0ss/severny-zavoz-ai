/**
 * Hand-built SVG charts in the Monochrome palette: one y-axis each, thin marks, recessive grid,
 * a legend + direct labels for identity (grey hues alone never carry meaning), hover tooltips.
 */
import { useCallback, useId, useRef, useState, type ReactNode } from "react";

/* ------------------------------------------------------------ helpers */

function niceMax(v: number): number {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / p;
  const step = n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10;
  return step * p;
}

function Measured({ children, className, height }: { children: (w: number) => ReactNode; className?: string; height: number }) {
  // No guessed width: a chart drawn at a default 640 px before the first measure overflows a phone
  const [w, setW] = useState<number | null>(null);
  const roRef = useRef<ResizeObserver | null>(null);
  const setRef = useCallback((el: HTMLDivElement | null) => {
    roRef.current?.disconnect();
    roRef.current = null;
    if (!el) return;
    setW(Math.max(240, Math.round(el.getBoundingClientRect().width)));
    if (typeof ResizeObserver !== "undefined") {
      roRef.current = new ResizeObserver(([e]) => setW(Math.max(240, Math.round(e.contentRect.width))));
      roRef.current.observe(el);
    }
  }, []);
  return (
    <div ref={setRef} className={className} style={{ height, position: "relative" }}>
      {w != null && children(w)}
    </div>
  );
}

export function Legend({ items }: { items: Array<{ label: string; swatch: ReactNode }> }) {
  return (
    <ul className="chart-legend">
      {items.map((i) => (
        <li key={i.label}>
          {i.swatch}
          <span>{i.label}</span>
        </li>
      ))}
    </ul>
  );
}
export const SwatchLine = ({ dashed = false, color = "var(--ui-accent)" }: { dashed?: boolean; color?: string }) => (
  <svg width="18" height="8" aria-hidden="true">
    <line x1="1" y1="4" x2="17" y2="4" stroke={color} strokeWidth="2" strokeDasharray={dashed ? "4 3" : undefined} strokeLinecap="round" />
  </svg>
);
export const SwatchBox = ({ color }: { color: string }) => <span className="sw-box" style={{ background: color }} aria-hidden="true" />;

/* ------------------------------------------------------------ area / line chart */

export interface XYPoint {
  x: number;
  y: number;
}
export interface XYSeries {
  id: string;
  label: string;
  points: XYPoint[];
  variant: "area" | "line" | "dashed";
  color?: string;
}

export function AreaChart({
  series,
  height = 260,
  xFormat,
  yFormat,
  yMax,
  refLines = [],
  testId,
  ariaLabel,
  xTickValues,
  xTipFormat,
}: {
  series: XYSeries[];
  height?: number;
  xFormat: (x: number) => string;
  yFormat: (y: number) => string;
  yMax?: number;
  refLines?: Array<{ y: number; label: string; tone?: "neutral" | "critical" }>;
  testId?: string;
  ariaLabel: string;
  /** Explicit x tick positions (e.g. week starts); default: up to 5 evenly spaced. */
  xTickValues?: number[];
  /** Tooltip title for the hovered x (default: xFormat). */
  xTipFormat?: (x: number) => string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const all = series.flatMap((s) => s.points);
  const gid = `ag-${useId().replace(/:/g, "")}`;
  if (!all.length) return <div className="chart-empty">Нет данных для графика</div>;
  const xMin = Math.min(...all.map((p) => p.x));
  const xMax = Math.max(...all.map((p) => p.x));
  const top = yMax ?? niceMax(Math.max(...all.map((p) => p.y), ...refLines.map((r) => r.y)) * 1.05);
  const xsSorted = Array.from(new Set(all.map((p) => p.x))).sort((a, b) => a - b);
  const areaColor = series.find((s) => s.variant === "area")?.color ?? "var(--ui-strong)";
  const tipTitle = xTipFormat ?? xFormat;

  return (
    <Measured className="chart" height={height}>
      {(w) => {
        const m = { l: 48, r: 14, t: 12, b: 26 };
        const iw = w - m.l - m.r;
        const ih = height - m.t - m.b;
        const sx = (x: number) => m.l + (xMax === xMin ? iw / 2 : ((x - xMin) / (xMax - xMin)) * iw);
        const sy = (y: number) => m.t + ih - (y / top) * ih;
        const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * top);
        const xTicks =
          xTickValues?.filter((x) => x >= xMin && x <= xMax) ??
          (xsSorted.length <= 6 ? xsSorted : [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(xMin + f * (xMax - xMin))));
        const hoverX = hover != null ? xsSorted[hover] : null;
        return (
          <>
            <svg width={w} height={height} role="img" aria-label={ariaLabel} data-testid={testId}>
              <defs>
                <linearGradient id={gid} x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor={areaColor} stopOpacity="0.32" />
                  <stop offset="100%" stopColor={areaColor} stopOpacity="0.02" />
                </linearGradient>
              </defs>
              {ticks.map((t) => (
                <g key={t}>
                  <line x1={m.l} x2={w - m.r} y1={sy(t)} y2={sy(t)} className="grid" />
                  <text x={m.l - 8} y={sy(t) + 3.5} className="tick" textAnchor="end">
                    {yFormat(t)}
                  </text>
                </g>
              ))}
              {xTicks.map((x, i) => (
                <text key={`${x}-${i}`} x={sx(x)} y={height - 8} className="tick" textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}>
                  {xFormat(x)}
                </text>
              ))}
              {refLines.map((r) => (
                <g key={r.label}>
                  <line x1={m.l} x2={w - m.r} y1={sy(r.y)} y2={sy(r.y)} className={`ref-line ${r.tone === "critical" ? "is-critical" : ""}`} />
                  <text x={w - m.r} y={sy(r.y) - 4} className={`ref-label ${r.tone === "critical" ? "is-critical" : ""}`} textAnchor="end">
                    {r.label}
                  </text>
                </g>
              ))}
              {series.map((s) => {
                if (!s.points.length) return null;
                const pts = [...s.points].sort((a, b) => a.x - b.x);
                const line = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");
                return (
                  <g key={s.id}>
                    {s.variant === "area" && pts.length > 1 && (
                      <path d={`${line}L${sx(pts[pts.length - 1].x)},${sy(0)}L${sx(pts[0].x)},${sy(0)}Z`} fill={`url(#${gid})`} />
                    )}
                    <path
                      d={line}
                      fill="none"
                      stroke={s.color ?? "var(--ui-accent)"}
                      strokeWidth="2"
                      strokeLinejoin="round"
                      strokeLinecap="round"
                      strokeDasharray={s.variant === "dashed" ? "5 4" : undefined}
                    />
                    {pts.length === 1 && <circle cx={sx(pts[0].x)} cy={sy(pts[0].y)} r="4" fill={s.color ?? "var(--ui-accent)"} />}
                  </g>
                );
              })}
              {hoverX != null && (
                <g>
                  <line x1={sx(hoverX)} x2={sx(hoverX)} y1={m.t} y2={m.t + ih} className="crosshair" />
                  {series.map((s) => {
                    const p = s.points.find((q) => q.x === hoverX);
                    return p ? <circle key={s.id} cx={sx(p.x)} cy={sy(p.y)} r="4" fill="var(--ui-surface)" stroke={s.color ?? "var(--ui-accent)"} strokeWidth="2" /> : null;
                  })}
                </g>
              )}
              <rect
                x={m.l}
                y={m.t}
                width={iw}
                height={ih}
                fill="transparent"
                onMouseLeave={() => setHover(null)}
                onMouseMove={(e) => {
                  const box = (e.currentTarget as SVGRectElement).getBoundingClientRect();
                  const x = xMin + ((e.clientX - box.left) / box.width) * (xMax - xMin);
                  let best = 0;
                  xsSorted.forEach((v, i) => {
                    if (Math.abs(v - x) < Math.abs(xsSorted[best] - x)) best = i;
                  });
                  setHover(best);
                }}
              />
            </svg>
            {hoverX != null && (
              <div
                className="chart-tip"
                style={sx(hoverX) > w - 210 ? { right: Math.max(0, w - sx(hoverX) + 10), top: 8 } : { left: Math.max(0, sx(hoverX) + 10), top: 8 }}
                role="status"
              >
                <strong>{tipTitle(hoverX)}</strong>
                {series.map((s) => {
                  const p = s.points.find((q) => q.x === hoverX);
                  return p ? (
                    <span key={s.id} className="tip-row">
                      <i className="tip-swatch" style={{ background: s.color ?? "var(--ui-accent)" }} aria-hidden="true" />
                      {s.label}: <b className="tnum">{yFormat(p.y)}</b>
                    </span>
                  ) : null;
                })}
              </div>
            )}
          </>
        );
      }}
    </Measured>
  );
}

/* ------------------------------------------------------------ donut */

export interface DonutSegment {
  id: string;
  label: string;
  value: number;
  color: string;
}

export function DonutChart({
  segments,
  centerValue,
  centerLabel,
  format,
  testId,
}: {
  segments: DonutSegment[];
  centerValue: string;
  centerLabel: string;
  format: (v: number) => string;
  testId?: string;
}) {
  const [hover, setHover] = useState<string | null>(null);
  const total = segments.reduce((a, s) => a + Math.max(0, s.value), 0);
  const share = (value: number) => {
    const pct = total > 0 ? 100 * value / total : 0;
    return pct > 0 && pct < 0.1 ? "<0,1%" : `${pct.toFixed(1).replace(".", ",")}%`;
  };
  const size = 200;
  const r = 78;
  const sw = 20;
  const c = 2 * Math.PI * r;
  const gap = segments.filter((s) => s.value > 0).length > 1 ? 3 : 0;
  let acc = 0;
  return (
    <div className="donut" data-testid={testId}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label={`${centerLabel}: ${centerValue}`}>
        <g transform={`rotate(-90 ${size / 2} ${size / 2})`}>
          <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--ui-soft)" strokeWidth={sw} />
          {total > 0 &&
            segments.map((s) => {
              if (s.value <= 0) return null;
              const len = (s.value / total) * c;
              const dash = Math.max(0.5, len - gap);
              const el = (
                <circle
                  key={s.id}
                  cx={size / 2}
                  cy={size / 2}
                  r={r}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={hover === s.id ? sw + 5 : sw}
                  strokeDasharray={`${dash} ${c - dash}`}
                  className={`donut-seg ${hover && hover !== s.id ? "is-dim" : ""}`}
                  strokeDashoffset={-acc}
                  onMouseEnter={() => setHover(s.id)}
                  onMouseLeave={() => setHover(null)}
                >
                  <title>{`${s.label}: ${format(s.value)} (${share(s.value)})`}</title>
                </circle>
              );
              acc += len;
              return el;
            })}
        </g>
        {(() => {
          const hs = hover ? segments.find((x) => x.id === hover) : null;
          return (
            <>
              <text x={size / 2} y={size / 2 - 2} textAnchor="middle" className="donut-value tnum">
                {hs && total > 0 ? share(hs.value) : centerValue}
              </text>
              <text x={size / 2} y={size / 2 + 16} textAnchor="middle" className="donut-label">
                {hs ? hs.label : centerLabel}
              </text>
            </>
          );
        })()}
      </svg>
      <ul className="donut-legend">
        {segments.map((s) => (
          <li key={s.id} className={hover === s.id ? "is-hover" : hover ? "is-dim" : ""} onMouseEnter={() => setHover(s.id)} onMouseLeave={() => setHover(null)}>
            <SwatchBox color={s.color} />
            <span className="dl-label">{s.label}</span>
            <span className="dl-val tnum">{format(s.value)}</span>
            <span className="dl-share tnum">{total > 0 ? share(s.value) : "н/д"}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/* ------------------------------------------------------------ paired rounded bars (small multiples) */

export interface PairedMetric {
  id: string;
  label: string;
  unit: string;
  a: number | null;
  b: number | null;
  provenanceA: string;
  provenanceB: string;
  format: (v: number) => string;
  better: "lower" | "higher";
}

/** One mini chart per metric (different units never share an axis). */
export function PairedBars({ metrics, labelA, labelB }: { metrics: PairedMetric[]; labelA: string; labelB: string }) {
  return (
    <div className="paired-grid">
      {metrics.map((m) => {
        const max = niceMax(Math.max(m.a ?? 0, m.b ?? 0) * 1.1);
        const h = (m.a ?? 0) === 0 && (m.b ?? 0) === 0 ? 0 : 150;
        const bar = (v: number | null, cls: string, label: string, _prov: string) => {
          const bh = !v ? 0 : Math.max(2, (v / max) * h);
          return (
            <div className={`pb-col ${v == null ? "is-empty" : ""}`} title={`${label}: ${v == null ? "не учитывалось" : `${m.format(v)} ${m.unit}`}`}>
              <span className="pb-val tnum">{v == null ? "—" : m.format(v)}</span>
              <div className="pb-track" style={{ height: h }}>
                {v != null && <div className={`pb-bar ${cls}`} style={{ height: bh }} />}
              </div>
              <span className="pb-cap">{label}</span>
              {v == null && <span className="prov-tag">не учитывалось</span>}
            </div>
          );
        };
        const delta = m.a != null && m.b != null ? m.b - m.a : null;
        const good = delta != null && delta !== 0 && (m.better === "lower" ? delta < 0 : delta > 0);
        const bad = delta != null && delta !== 0 && !good;
        return (
          <figure
            key={m.id}
            className="pb-card"
            data-testid={`retro-metric-${m.id}`}
            data-value-a={m.a ?? ""}
            data-value-b={m.b ?? ""}
          >
            <figcaption>
              <span>{m.label}</span>
              <span className="pb-unit">{m.unit}</span>
            </figcaption>
            <div className="pb-bars">
              {bar(m.a, "is-a", labelA, m.provenanceA)}
              {bar(m.b, "is-b", labelB, m.provenanceB)}
            </div>
            <div className={`pb-delta tnum ${good ? "is-good" : bad ? "is-bad" : ""}`}>
              {delta == null ? "Сравнение недоступно" : `Разница ${delta > 0 ? "+" : delta < 0 ? "−" : ""}${m.format(Math.abs(delta))} ${m.unit}`}
            </div>
          </figure>
        );
      })}
    </div>
  );
}

export { PROV_RU } from "../../ops/labels";

/* ------------------------------------------------------------ forecast chart */

export interface ForecastChartData {
  fact: XYPoint[];
  /** Base forecast (median). */
  p50: XYPoint[];
  /** Cautious risk corridor: lo = cautious estimate (p05), hi = base forecast. */
  band: Array<{ x: number; lo: number; hi: number }>;
  asOfX: number | null;
  /** Loaded river vessel: required depth, cm. */
  threshold: number;
  /** Shallow-draft barge (lighter): required depth, cm. */
  lighterThreshold?: number | null;
}

export type PassVerdict = { label: string; tone: "ok" | "warn" | "high" | "critical" };

/** Passability verdict of one forecast day for the dispatcher. */
export function passVerdict(p50: number, p05: number, ship: number, barge: number | null | undefined): PassVerdict {
  if (p05 >= ship) return { label: "Пройдёт судно", tone: "ok" };
  if (p50 >= ship) return { label: "Пройдёт судно, есть риск", tone: "warn" };
  if (barge != null && p50 >= barge) return { label: "Только баржа", tone: "high" };
  return { label: "Стоп", tone: "critical" };
}

export function ForecastChart({ data, xFormat, height = 320 }: { data: ForecastChartData; xFormat: (x: number) => string; height?: number }) {
  const [hover, setHover] = useState<number | null>(null);
  const gid = `fc-${useId().replace(/:/g, "")}`;
  const xs = [...data.fact.map((p) => p.x), ...data.p50.map((p) => p.x)];
  if (!xs.length) return <div className="chart-empty">Нет данных прогноза</div>;
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const lighter = data.lighterThreshold ?? null;
  const allYs = [
    ...data.fact.map((p) => p.y),
    ...data.p50.map((p) => p.y),
    ...data.band.map((b) => b.lo),
    ...data.band.map((b) => b.hi),
    data.threshold,
    ...(lighter != null ? [lighter] : []),
  ];
  const rawMin = Math.min(...allYs);
  const rawMax = Math.max(...allYs);
  const yMin = Math.max(0, Math.floor((rawMin - 35) / 50) * 50);
  const yTop = Math.max(yMin + 100, Math.ceil((rawMax + 35) / 50) * 50);
  const ySpan = Math.max(1, yTop - yMin);
  const allX = Array.from(new Set(xs)).sort((a, b) => a - b);
  return (
    <Measured className="chart fc-chart" height={height}>
      {(w) => {
        const m = { l: 52, r: 16, t: 30, b: 28 };
        const iw = w - m.l - m.r;
        const ih = height - m.t - m.b;
        const sx = (x: number) => m.l + ((x - xMin) / Math.max(1, xMax - xMin)) * iw;
        const sy = (y: number) => m.t + ih - ((y - yMin) / ySpan) * ih;
        const path = (pts: XYPoint[]) => pts.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");
        const band =
          data.band.length > 1
            ? `${data.band.map((b, i) => `${i ? "L" : "M"}${sx(b.x)},${sy(b.hi)}`).join("")}${[...data.band]
                .reverse()
                .map((b) => `L${sx(b.x)},${sy(b.lo)}`)
                .join("")}Z`
            : "";
        const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => yMin + f * ySpan);
        const xTicks = (w < 400 ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]).map((f) => xMin + f * (xMax - xMin));
        const hx = hover != null ? allX[hover] : null;
        const at = (pts: XYPoint[], x: number) => pts.find((p) => p.x === x);
        const fcStart = data.asOfX != null ? sx(data.asOfX) : null;
        const tipFact = hx != null ? at(data.fact, hx) : undefined;
        const tipP50 = hx != null ? at(data.p50, hx) : undefined;
        const tipBand = hx != null ? data.band.find((b) => b.x === hx) : undefined;
        const verdict = tipP50 && tipBand ? passVerdict(tipP50.y, tipBand.lo, data.threshold, lighter) : null;
        return (
          <>
            <svg width={w} height={height} role="img" aria-label="Глубина на перекате: факт замеров, базовый прогноз на 14 суток и осторожный коридор риска" data-testid="forecast-chart">
              <defs>
                <linearGradient id={`${gid}-band`} x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor="var(--viz-plan)" stopOpacity="0.26" />
                  <stop offset="100%" stopColor="var(--viz-plan)" stopOpacity="0.1" />
                </linearGradient>
              </defs>
              {fcStart != null && <rect x={fcStart} y={m.t} width={Math.max(0, w - m.r - fcStart)} height={ih} className="fc-zone" />}
              {ticks.map((t) => (
                <g key={t}>
                  <line x1={m.l} x2={w - m.r} y1={sy(t)} y2={sy(t)} className="grid" />
                  <text x={m.l - 8} y={sy(t) + 3.5} className="tick" textAnchor="end">
                    {Math.round(t)}
                  </text>
                </g>
              ))}
              <text x={m.l - 8} y={m.t - 12} className="tick" textAnchor="end">
                см
              </text>
              {xTicks.map((x, i) => (
                <text key={i} x={sx(x)} y={height - 8} className="tick" textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}>
                  {xFormat(x)}
                </text>
              ))}
              {band && <path d={band} fill={`url(#${gid}-band)`} className="fc-band-fill" />}
              <line x1={m.l} x2={w - m.r} y1={sy(data.threshold)} y2={sy(data.threshold)} className="ref-line is-critical fc-ship" />
              <text x={w - m.r - 4} y={sy(data.threshold) - 6} textAnchor="end" className="ref-label fc-ship-label" style={{ paintOrder: "stroke", stroke: "var(--ui-surface)", strokeWidth: 4 }}>
                Судно с грузом · {data.threshold} см
              </text>
              {lighter != null && (
                <>
                  <line x1={m.l} x2={w - m.r} y1={sy(lighter)} y2={sy(lighter)} className="ref-line fc-barge" />
                  <text x={w - m.r - 4} y={sy(lighter) - 6} textAnchor="end" className="ref-label fc-barge-label" style={{ paintOrder: "stroke", stroke: "var(--ui-surface)", strokeWidth: 4 }}>
                    Баржа-паузка · {lighter} см
                  </text>
                </>
              )}
              {data.asOfX != null && (
                <g>
                  <line x1={sx(data.asOfX)} x2={sx(data.asOfX)} y1={m.t - 8} y2={m.t + ih} className="asof-line" />
                  <text x={sx(data.asOfX)} y={m.t - 14} className="fc-asof-label" textAnchor={sx(data.asOfX) > w - 150 ? "end" : "middle"}>
                    Дата расчёта
                  </text>
                </g>
              )}
              <path d={path(data.fact)} fill="none" className="fc-fact-line" />
              {data.fact.map((p) => (
                <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r="3.5" className="fc-fact-dot" />
              ))}
              <path d={path(data.p50)} fill="none" className="fc-p50-line" />
              {hx != null && <line x1={sx(hx)} x2={sx(hx)} y1={m.t} y2={m.t + ih} className="crosshair" />}
              {tipP50 && <circle cx={sx(tipP50.x)} cy={sy(tipP50.y)} r="4.5" className="fc-hover-dot" />}
              {tipBand && <circle cx={sx(tipBand.x)} cy={sy(tipBand.lo)} r="3.5" className="fc-hover-dot is-lo" />}
              {tipFact && <circle cx={sx(tipFact.x)} cy={sy(tipFact.y)} r="5" className="fc-hover-dot is-fact" />}
              <rect
                x={m.l}
                y={m.t}
                width={iw}
                height={ih}
                fill="transparent"
                onMouseLeave={() => setHover(null)}
                onMouseMove={(e) => {
                  const box = (e.currentTarget as SVGRectElement).getBoundingClientRect();
                  const x = xMin + ((e.clientX - box.left) / box.width) * (xMax - xMin);
                  let best = 0;
                  allX.forEach((v, i) => {
                    if (Math.abs(v - x) < Math.abs(allX[best] - x)) best = i;
                  });
                  setHover(best);
                }}
              />
            </svg>
            {hx != null && (
              <div
                className="chart-tip fc-tip"
                style={sx(hx) > w - 230 ? { right: Math.max(0, w - sx(hx) + 12), top: m.t } : { left: Math.max(0, sx(hx) + 12), top: m.t }}
                role="status"
              >
                <strong>{xFormat(hx)}</strong>
                {tipFact && (
                  <span className="tip-row">
                    <i className="tip-swatch" style={{ background: "var(--ui-text)" }} aria-hidden="true" />
                    Факт замера: <b className="tnum">{Math.round(tipFact.y)} см</b>
                  </span>
                )}
                {tipP50 && (
                  <span className="tip-row">
                    <i className="tip-swatch" style={{ background: "var(--viz-plan)" }} aria-hidden="true" />
                    Базовый прогноз: <b className="tnum">{Math.round(tipP50.y)} см</b>
                  </span>
                )}
                {tipBand && (
                  <span className="tip-row">
                    <i className="tip-swatch is-soft" style={{ background: "var(--viz-plan)" }} aria-hidden="true" />
                    С безопасным запасом: <b className="tnum">{Math.round(tipBand.lo)} см</b>
                  </span>
                )}
                {verdict && <span className={`tip-verdict is-${verdict.tone}`}>{verdict.label}</span>}
              </div>
            )}
          </>
        );
      }}
    </Measured>
  );
}
