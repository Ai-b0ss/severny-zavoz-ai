import { useState } from "react";
import { Download } from "lucide-react";
import { type Compare2026Response, fmt, fmtSigned, type Provenance } from "../api/client";

interface ComparePanelProps {
  compare: Compare2026Response;
}

function downloadSvgPng(svgEl: SVGSVGElement | null, filename: string) {
  if (!svgEl) return;
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue("--surface-raised").trim() || "#ffffff";
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const w = 520;
  const h = 235;
  clone.setAttribute("width", String(w));
  clone.setAttribute("height", String(h));
  let raw = new XMLSerializer().serializeToString(clone);
  for (const v of [
    "--accent-primary",
    "--status-danger",
    "--status-success",
    "--status-violet",
    "--text-primary",
    "--text-muted",
    "--border-subtle",
  ]) {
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

export function ComparePanel({ compare }: ComparePanelProps) {
  const [onlyDiff, setOnlyDiff] = useState(false);
  const [wfSvg, setWfSvg] = useState<SVGSVGElement | null>(null);

  const f = compare.as_was_2026;
  const b = compare.baseline_scenario.summary;
  const o = compare.optimistic_scenario.summary;
  const d = compare.deltas;

  const factCost = f.estimated_total_cost_mln_rub;
  const baseCost = b.total_cost_mln_rub;
  const optCost = o.total_cost_mln_rub;
  const baseDelta = Number((factCost - baseCost).toFixed(1));
  const stepOptDelta = Number((baseCost - optCost).toFixed(1));

  const wfCols = [
    { label: "Оценка 2026", base: 0, val: factCost, signedDelta: 0, color: "var(--status-danger)", delta: false },
    {
      label: "Экономия 14с",
      base: Math.min(factCost, baseCost),
      val: Math.abs(baseDelta),
      signedDelta: -baseDelta,
      color: baseDelta >= 0 ? "var(--status-success)" : "var(--status-danger)",
      delta: true,
    },
    { label: "Базовый", base: 0, val: baseCost, signedDelta: 0, color: "var(--accent-primary)", delta: false },
    {
      label: "+ДЗЗ 21с",
      base: Math.min(baseCost, optCost),
      val: Math.abs(stepOptDelta),
      signedDelta: -stepOptDelta,
      color: stepOptDelta >= 0 ? "var(--status-violet)" : "var(--status-danger)",
      delta: true,
    },
    { label: "Оптимист.", base: 0, val: optCost, signedDelta: 0, color: "var(--accent-primary)", delta: false },
  ];

  const W = 460;
  const H = 215;
  const padL = 44;
  const padR = 12;
  const padT = 24;
  const padB = 34;
  const maxVal = Math.max(factCost, baseCost, optCost, 1) * 1.12;
  const yFor = (v: number) => padT + ((maxVal - v) / maxVal) * (H - padT - padB);
  const stepW = (W - padL - padR) / wfCols.length;

  const flightsText =
    d.baseline_avia_flights_avoided === d.optimistic_avia_flights_avoided
      ? `${d.baseline_avia_flights_avoided}`
      : `${d.baseline_avia_flights_avoided}–${d.optimistic_avia_flights_avoided}`;

  const fp = f.field_provenance ?? {};
  const provOf = (key: string, fallback: Provenance): Provenance => fp[key] ?? fallback;
  const aviaFactProv = provOf("emergency_aviation_flights", f.provenance);
  const demurrageProv: Provenance = compare.baseline_scenario.fleet_metrics?.provenance ?? "MODEL";
  const demurrageSaving = d.demurrage_saving_baseline_mln_rub ?? 0;

  const compareRows = [
    {
      metric: "Итоговая стоимость",
      fact: `${fmt(factCost)} млн ₽`,
      base: `${fmt(baseCost)} млн ₽`,
      opt: `${fmt(optCost)} млн ₽`,
      prov: provOf("estimated_total_cost_mln_rub", "MODEL"),
      differs: factCost !== baseCost || baseCost !== optCost,
      bestCol: optCost <= baseCost ? "opt" : "base",
    },
    {
      metric: "Исполнение 1-й кат. (411-ФЗ)",
      fact: `${f.river_completion_pct}% (река)`,
      base: `${b.cat1_completion_pct}%`,
      opt: `${o.cat1_completion_pct}%`,
      prov: provOf("river_completion_pct", f.provenance),
      differs: true,
      bestCol: "opt",
    },
    {
      metric: "Экстренный авиамост",
      fact: `${fmt(f.emergency_aviation_tons)} т (${f.emergency_aviation_flights} р.)`,
      base: `${fmt(b.aviation_tons)} т (${b.aviation_flights_count} р.)`,
      opt: `${fmt(o.aviation_tons)} т (${o.aviation_flights_count} р.)`,
      prov: aviaFactProv,
      differs: f.emergency_aviation_flights !== b.aviation_flights_count || b.aviation_flights_count !== o.aviation_flights_count,
      bestCol: o.aviation_flights_count <= b.aviation_flights_count ? "opt" : "base",
    },
    {
      metric: "Лихтеровка (паузка)",
      fact: "0 т",
      base: `${fmt(b.lighterage_tons)} т`,
      opt: `${fmt(o.lighterage_tons)} т`,
      prov: b.provenance ?? ("MODEL" as const),
      differs: b.lighterage_tons > 0 || o.lighterage_tons > 0,
      bestCol: "opt",
    },
    {
      metric: "План завоза (регион)",
      fact: `${fmt(f.planned_tons)} т`,
      base: `${fmt(b.total_planned_tons)} т`,
      opt: `${fmt(o.total_planned_tons)} т`,
      prov: provOf("planned_tons", f.provenance),
      differs: false,
      bestCol: "",
    },
  ].filter((r) => (!onlyDiff ? true : r.differs));

  return (
    <>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Экономия (Базовый)</div>
          <div className={`kpi-value ${d.baseline_cost_saving_mln_rub >= 0 ? "ok" : "danger"}`}>
            {fmtSigned(d.baseline_cost_saving_mln_rub)} млн ₽
          </div>
          <div className="kpi-sub">
            <span className={`badge badge-${d.provenance}`}>{d.provenance}</span> против 2026
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Экономия (+ДЗЗ 21 сут)</div>
          <div className={`kpi-value ${d.optimistic_cost_saving_mln_rub >= 0 ? "ok" : "danger"}`}>
            {fmtSigned(d.optimistic_cost_saving_mln_rub)} млн ₽
          </div>
          <div className="kpi-sub">
            <span className="badge badge-dzz">ДЗЗ</span> опережение
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Спасено авиарейсов</div>
          <div className="kpi-value">{flightsText}</div>
          <div className="kpi-sub">
            <span>из {f.emergency_aviation_flights} р. 2026 ({fmt(f.emergency_aviation_tons)} т)</span>
            <span className={`badge badge-${aviaFactProv}`}>{aviaFactProv}</span>
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Демередж флота</div>
          <div className={`kpi-value ${demurrageSaving >= 0 ? "ok" : "danger"}`}>
            {fmtSigned(demurrageSaving)} млн ₽
          </div>
          <div className="kpi-sub">
            <span className={`badge badge-${demurrageProv}`}>{demurrageProv}</span>
            <span>{compare.baseline_scenario.fleet_metrics?.carrier_name ?? "ЛОРП / ЕРП"}</span>
          </div>
        </div>
      </div>

      {/* Custom SVG Cost Savings Chart with 2x PNG export */}
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Экономия затрат 2026, млн ₽</h3>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => downloadSvgPng(wfSvg, `waterfall_${compare.region_id}.png`)}
          >
            <Download size={12} /> PNG
          </button>
        </div>

        <svg ref={setWfSvg} viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const v = Math.round(maxVal * frac);
            const y = yFor(v);
            return (
              <g key={frac}>
                <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--hairline)" strokeWidth="1" />
                <text x={padL - 5} y={y + 3} textAnchor="end" fontSize="9" fill="var(--text-muted)" fontFamily="var(--font-mono)">
                  {v}
                </text>
              </g>
            );
          })}

          {wfCols.map((col, idx) => {
            const x = padL + idx * stepW + stepW * 0.16;
            const bw = stepW * 0.68;
            const top = yFor(col.base + col.val);
            const bot = yFor(col.base);
            const bh = Math.max(3, bot - top);
            const labelVal = col.delta ? fmtSigned(col.signedDelta) : fmt(col.val);
            return (
              <g key={col.label}>
                <rect x={x} y={top} width={bw} height={bh} rx="4" fill={col.color} />
                <text
                  x={x + bw / 2}
                  y={top - 5}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="700"
                  fill="var(--text-primary)"
                  fontFamily="var(--font-mono)"
                >
                  {labelVal}
                </text>
                <text
                  x={x + bw / 2}
                  y={H - 12}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="600"
                  fill="var(--text-muted)"
                >
                  {col.label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Comparison Matrix with "Only differences" toggle */}
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Факт 2026 и расчётные сценарии</h3>
          <button
            type="button"
            className={`toggle-chip ${onlyDiff ? "on" : ""}`}
            style={{ padding: "4px 8px", fontSize: 11.5 }}
            onClick={() => setOnlyDiff((v) => !v)}
          >
            Только различия
          </button>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Показатель</th>
                <th>Факт 2026</th>
                <th>Базовый</th>
                <th>+ДЗЗ</th>
              </tr>
            </thead>
            <tbody>
              {compareRows.map((row) => (
                <tr key={row.metric}>
                  <td>
                    <div style={{ fontWeight: 600 }}>{row.metric}</div>
                    <span className={`badge badge-${row.prov}`} style={{ marginTop: 3 }}>{row.prov}</span>
                  </td>
                  <td className="mono">{row.fact}</td>
                  <td className={`mono ${row.bestCol === "base" ? "best-cell" : ""}`}>{row.base}</td>
                  <td className={`mono ${row.bestCol === "opt" ? "best-cell" : ""}`}>{row.opt}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Sensitivity +/- 20% + Provenance Notes */}
      <div className="card">
        <h3 className="card-title" style={{ marginBottom: 8 }}>Чувствительность экономии (±20% к тарифам)</h3>
        <table className="data-table">
          <thead>
            <tr><th>Сценарий тарифов</th><th>Базовый</th><th>Оптимист. +ДЗЗ</th><th>Метка</th></tr>
          </thead>
          <tbody>
            <tr>
              <td>Консервативный (−20%)</td>
              <td className="mono">{fmtSigned(d.baseline_cost_saving_mln_rub * 0.8)} млн ₽</td>
              <td className="mono">{fmtSigned(d.optimistic_cost_saving_mln_rub * 0.8)} млн ₽</td>
              <td><span className="badge badge-ASSUMPTION">ASSUMPTION</span></td>
            </tr>
            <tr>
              <td><strong>Базовые тарифы (0%)</strong></td>
              <td className="mono best-cell">{fmtSigned(d.baseline_cost_saving_mln_rub)} млн ₽</td>
              <td className="mono best-cell">{fmtSigned(d.optimistic_cost_saving_mln_rub)} млн ₽</td>
              <td><span className="badge badge-MODEL">MODEL</span></td>
            </tr>
            <tr>
              <td>Стресс-рост (+20%)</td>
              <td className="mono">{fmtSigned(d.baseline_cost_saving_mln_rub * 1.2)} млн ₽</td>
              <td className="mono">{fmtSigned(d.optimistic_cost_saving_mln_rub * 1.2)} млн ₽</td>
              <td><span className="badge badge-ASSUMPTION">ASSUMPTION</span></td>
            </tr>
          </tbody>
        </table>
        <div className="meta-line" style={{ marginTop: 10 }}>
          <strong>Фактура 2026:</strong> {f.provenance_notes}
        </div>
      </div>
    </>
  );
}
