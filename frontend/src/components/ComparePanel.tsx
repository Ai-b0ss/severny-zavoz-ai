import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Check, Download, Grid3X3, ShieldCheck } from "lucide-react";
import {
  api,
  type Compare2026Response,
  fmt,
  fmtInt,
  fmtSigned,
  fmtWaterDrop,
  type Provenance,
  scenarioLabelForRegion,
  scenarioShortForRegion,
} from "../api/client";

interface ComparePanelProps {
  compare: Compare2026Response;
  sentinelAvailable?: boolean;
}

function niceScale(rawMax: number, tickCount = 4): { top: number; ticks: number[] } {
  const safeMax = Math.max(10, rawMax);
  const roughStep = safeMax / tickCount;
  const pow10 = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / pow10;
  let niceNorm = 1;
  if (norm <= 1) niceNorm = 1;
  else if (norm <= 1.5) niceNorm = 1.5;
  else if (norm <= 2) niceNorm = 2;
  else if (norm <= 2.5) niceNorm = 2.5;
  else if (norm <= 5) niceNorm = 5;
  else niceNorm = 10;
  const step = niceNorm * pow10;
  const top = Math.ceil(safeMax / step) * step;
  const ticks: number[] = [];
  for (let v = 0; v <= top + step * 0.01; v += step) {
    ticks.push(Math.round(v));
  }
  return { top, ticks };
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

export function ComparePanel({ compare, sentinelAvailable }: ComparePanelProps) {
  const [onlyDiff, setOnlyDiff] = useState(false);
  const [wfSvg, setWfSvg] = useState<SVGSVGElement | null>(null);

  const sensitivityQuery = useQuery({
    queryKey: ["sensitivity", compare.region_id],
    queryFn: () => api.sensitivity(compare.region_id),
    retry: false,
    staleTime: 60_000,
  });
  const sensitivity = sensitivityQuery.data ?? null;

  const hasDzz =
    sentinelAvailable ??
    compare.sentinel_available ??
    Boolean(
      compare.optimistic_scenario.scenario_label_ru?.includes("ДЗЗ") ||
        compare.scenario_labels_ru?.optimistic?.includes("ДЗЗ") ||
        compare.optimistic_scenario_label_ru?.includes("ДЗЗ")
    );

  const consLabelFull = scenarioLabelForRegion(
    "baseline",
    hasDzz,
    compare.baseline_scenario.scenario_label_ru ??
      compare.scenario_labels_ru?.baseline ??
      compare.baseline_scenario_label_ru
  );
  const baseLabelFull = scenarioLabelForRegion(
    "optimistic",
    hasDzz,
    compare.optimistic_scenario.scenario_label_ru ??
      compare.scenario_labels_ru?.optimistic ??
      compare.optimistic_scenario_label_ru
  );
  const consLabelShort = scenarioShortForRegion("baseline", hasDzz);
  const baseLabelShort = scenarioShortForRegion("optimistic", hasDzz);

  const f = compare.as_was_2026;
  const b = compare.baseline_scenario.summary;
  const o = compare.optimistic_scenario.summary;
  const d = compare.deltas;

  // Same-methodology reference: status-quo season simulated by the same engine on actual 2026 depths.
  // Older payloads without it fall back to the flat-tariff estimate of the 2026 fact.
  const sq = compare.status_quo_2026 ?? null;
  const factCost = sq ? sq.total_cost_mln_rub : f.estimated_total_cost_mln_rub;
  const refLabel = sq ? "Статус-кво" : "Оценка 2026";
  const baseCost = b.total_cost_mln_rub;
  const optCost = o.total_cost_mln_rub;
  const baseDelta = Number((factCost - baseCost).toFixed(1));
  const stepOptDelta = Number((baseCost - optCost).toFixed(1));

  // TZ Scenario Naming: baseline (14d) = Осторожный, optimistic (21d) = Базовый (+ДЗЗ only on Sentinel basins)
  const wfCols = [
    { label: refLabel, base: 0, val: factCost, signedDelta: 0, color: "var(--status-danger)", delta: false },
    {
      label: "Экономия 14с",
      base: Math.min(factCost, baseCost),
      val: Math.abs(baseDelta),
      signedDelta: -baseDelta,
      color: baseDelta >= 0 ? "var(--status-success)" : "var(--status-danger)",
      delta: true,
    },
    { label: "Осторожный", base: 0, val: baseCost, signedDelta: 0, color: "var(--accent-primary)", delta: false },
    {
      label: hasDzz ? "+ДЗЗ 21с" : "+21с",
      base: Math.min(baseCost, optCost),
      val: Math.abs(stepOptDelta),
      signedDelta: -stepOptDelta,
      color: stepOptDelta >= 0 ? "var(--status-violet)" : "var(--status-danger)",
      delta: true,
    },
    { label: "Базовый", base: 0, val: optCost, signedDelta: 0, color: "var(--accent-primary)", delta: false },
  ];

  const W = 460;
  const H = 215;
  const padL = 48;
  const padR = 12;
  const padT = 24;
  const padB = 34;
  const { top: maxVal, ticks: yTicks } = niceScale(Math.max(factCost, baseCost, optCost, 1) * 1.08, 4);
  const yFor = (v: number) => padT + ((maxVal - v) / maxVal) * (H - padT - padB);
  const stepW = (W - padL - padR) / wfCols.length;

  const flightsText =
    d.baseline_avia_flights_avoided === d.optimistic_avia_flights_avoided
      ? `${d.baseline_avia_flights_avoided}`
      : `${d.baseline_avia_flights_avoided}–${d.optimistic_avia_flights_avoided}`;

  const fp = f.field_provenance ?? {};
  const provOf = (key: string, fallback: Provenance): Provenance => fp[key] ?? fallback;
  const aviaFactProv = provOf("emergency_aviation_flights", f.provenance);
  const fleetProv: Provenance = compare.baseline_scenario.fleet_metrics?.provenance ?? "MODEL";
  const idleSaving = d.demurrage_saving_baseline_mln_rub ?? 0;

  const cat1TimelyCons = b.cat1_timely_pre_freeze_pct ?? d.cat1_timely_baseline_pct ?? null;
  const cat1TimelyBase = o.cat1_timely_pre_freeze_pct ?? d.cat1_timely_optimistic_pct ?? null;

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
    ...(cat1TimelyCons != null && cat1TimelyBase != null
      ? [
          {
            metric: "1-я кат. до ледостава (411-ФЗ)",
            fact: sq ? `${fmt(sq.cat1_timely_pre_freeze_pct)}%` : `${fmt(f.river_completion_pct)}% (река)`,
            base: `${fmt(cat1TimelyCons)}%`,
            opt: `${fmt(cat1TimelyBase)}%`,
            prov: "MODEL" as Provenance,
            differs: true,
            bestCol: cat1TimelyBase >= cat1TimelyCons ? "opt" : "base",
          },
        ]
      : []),
    {
      metric: "1-я кат. всего (с автозимником)",
      fact: `${fmt(f.river_completion_pct)}% (река)`,
      base: `${fmt(b.cat1_completion_pct)}%`,
      opt: `${fmt(o.cat1_completion_pct)}%`,
      prov: provOf("river_completion_pct", f.provenance),
      differs: true,
      bestCol: "opt",
    },
    {
      metric: "Экстренный авиамост",
      fact: sq
        ? `${fmt(sq.aviation_tons)} т (${sq.aviation_flights} р.)`
        : `${fmt(f.emergency_aviation_tons)} т (${f.emergency_aviation_flights} р.)`,
      base: `${fmt(b.aviation_tons)} т (${b.aviation_flights_count} р.)`,
      opt: `${fmt(o.aviation_tons)} т (${o.aviation_flights_count} р.)`,
      prov: aviaFactProv,
      provLabel: `${aviaFactProv} / MODEL`,
      differs:
        f.emergency_aviation_flights !== b.aviation_flights_count ||
        b.aviation_flights_count !== o.aviation_flights_count,
      bestCol: o.aviation_flights_count <= b.aviation_flights_count ? "opt" : "base",
    },
    {
      metric: "Лихтеровка (паузка)",
      fact: sq ? `${fmt(sq.lighterage_tons)} т` : "0 т",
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

  // Real re-solved MILP relative modal-tariff robustness (±20%)
  const robCons = compare.baseline_scenario.robustness ?? null;
  const robBase = compare.optimistic_scenario.robustness ?? null;
  const bothRobust =
    robCons?.status === "ROBUST" && (robBase == null || robBase.status === "ROBUST");
  const bothInvariant =
    Boolean(robCons?.allocation_invariant) && (robBase == null || robBase.allocation_invariant);
  const changedAll = [
    ...(robCons?.changed_scenarios ?? []),
    ...(robBase?.changed_scenarios ?? []),
  ];

  // Sensitivity matrix bounds for subtle monochrome intensity tint
  const sensCosts = sensitivity?.grid.map((c) => c.total_cost_mln_rub) ?? [];
  const sensMinCost = sensCosts.length ? Math.min(...sensCosts) : 0;
  const sensMaxCost = sensCosts.length ? Math.max(...sensCosts) : 1;
  const sensSpan = Math.max(0.1, sensMaxCost - sensMinCost);
  const sensLookup = new Map<
    string,
    typeof sensitivity extends null ? never : NonNullable<typeof sensitivity>["grid"][number]
  >();
  if (sensitivity) {
    for (const cell of sensitivity.grid) {
      sensLookup.set(`${cell.water_drop_cm}::${cell.early_warning_days}`, cell);
    }
  }
  const allZeroGroundings = sensitivity
    ? sensitivity.grid.every((c) => (c.groundings ?? 0) === 0)
    : true;

  return (
    <>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Экономия: {consLabelFull}</div>
          <div className={`kpi-value ${d.baseline_cost_saving_mln_rub >= 0 ? "ok" : "danger"}`}>
            {fmtSigned(d.baseline_cost_saving_mln_rub)} млн ₽
          </div>
          <div className="kpi-sub">
            <span className={`badge badge-${d.provenance}`}>{d.provenance}</span>{" "}
            {sq ? "против статус-кво (та же модель)" : "против оценки 2026"}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Экономия: {baseLabelFull}</div>
          <div className={`kpi-value ${d.optimistic_cost_saving_mln_rub >= 0 ? "ok" : "danger"}`}>
            {fmtSigned(d.optimistic_cost_saving_mln_rub)} млн ₽
          </div>
          <div className="kpi-sub">
            {hasDzz ? (
              <>
                <span className="badge badge-dzz">ДЗЗ</span> опережение 21 сут
              </>
            ) : (
              <>
                <span className="badge badge-MODEL">MODEL</span> опережение 21 сут
              </>
            )}
          </div>
        </div>
        <div className="kpi-card" data-testid="kpi-saved-flights-card">
          <div className="kpi-label">Спасено авиарейсов</div>
          <div className="kpi-value">
            {flightsText}
            <span className="badge badge-MODEL" style={{ fontSize: 11 }}>
              MODEL
            </span>
          </div>
          <div className="kpi-sub">
            <span>
              из {f.emergency_aviation_flights} р. 2026 ({fmt(f.emergency_aviation_tons)} т)
            </span>
            <span className={`badge badge-${aviaFactProv}`}>{aviaFactProv}</span>
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Простой флота (К1 перевозчик)</div>
          <div className={`kpi-value ${idleSaving >= 0 ? "ok" : "danger"}`}>
            {fmtSigned(idleSaving)} млн ₽
          </div>
          <div className="kpi-sub">
            <span className={`badge badge-${fleetProv}`}>{fleetProv}</span>
            <span>{compare.baseline_scenario.fleet_metrics?.carrier_name ?? "ЛОРП / ЕРП"}</span>
          </div>
        </div>
      </div>

      {(compare.rolling_days != null || compare.failed_trips != null || compare.actual_depth_source) && <div className="card" data-testid="rolling-retrospective-card">
        <div className="card-head"><h3 className="card-title">Ежедневная ретроспектива 2026</h3><span className="badge badge-MODEL">MODEL</span></div>
        <div className="forecast-detail-grid">
          {compare.rolling_days != null && <div>Дней перерасчёта <strong>{compare.rolling_days}</strong></div>}
          {compare.failed_trips != null && <div>Сорванных рейсов <strong>{compare.failed_trips}</strong></div>}
          {compare.optimistic_failed_trips != null && <div>Сорванных рейсов, 21 сутки <strong>{compare.optimistic_failed_trips}</strong></div>}
        </div>
        {compare.actual_depth_source && <div className="card-sub">Источник глубины при проверке рейсов: <span style={{ display: "inline-flex", gap: 5, flexWrap: "wrap" }}>{compare.actual_depth_source.split(",").map((source) => <span key={source} className={`badge badge-${source.trim().startsWith("FACT_2026") ? "FACT_2026" : "ASSUMPTION"}`}>{source.trim()}</span>)}</span></div>}
      </div>}

      {/* Custom SVG Cost Savings Waterfall with Cleanly Rounded Y-Ticks */}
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
          {yTicks.map((v) => {
            const y = yFor(v);
            return (
              <g key={v}>
                <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--hairline)" strokeWidth="1" />
                <text
                  x={padL - 6}
                  y={y + 3}
                  textAnchor="end"
                  fontSize="9"
                  fill="var(--text-muted)"
                  fontFamily="var(--font-mono)"
                >
                  {fmtInt(v)}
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
                <rect x={x} y={top} width={bw} height={bh} rx="3" fill={col.color} />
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

      {/* Comparison Matrix with "Only differences" toggle & TZ Scenario Headers */}
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">{sq ? "Статус-кво 2026 и расчётные сценарии" : "Факт 2026 и расчётные сценарии"}</h3>
          <button
            type="button"
            className={`toggle-chip ${onlyDiff ? "on" : ""}`}
            style={{ padding: "4px 8px", fontSize: 11.5 }}
            onClick={() => setOnlyDiff((v) => !v)}
          >
            Только различия
          </button>
        </div>

        {d.cost_comparison_basis_ru && (
          <div className="card-sub" data-testid="cost-basis-note">
            {d.cost_comparison_basis_ru}
            {sq?.calibration_vs_fact_ru ? ` ${sq.calibration_vs_fact_ru}` : ""}
          </div>
        )}

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Показатель</th>
                <th className="num-col">{sq ? "Статус-кво (модель)" : "Факт 2026"}</th>
                <th className="num-col">{consLabelShort}</th>
                <th className="num-col">{baseLabelShort}</th>
              </tr>
            </thead>
            <tbody>
              {compareRows.map((row) => (
                <tr key={row.metric}>
                  <td>
                    <div style={{ fontWeight: 600 }}>{row.metric}</div>
                    <span className={`badge badge-${row.prov}`} style={{ marginTop: 3 }}>
                      {"provLabel" in row && row.provLabel ? row.provLabel : row.prov}
                    </span>
                  </td>
                  <td className="mono num-col">{row.fact}</td>
                  <td className={`mono num-col ${row.bestCol === "base" ? "best-cell" : ""}`}>{row.base}</td>
                  <td className={`mono num-col ${row.bestCol === "opt" ? "best-cell" : ""}`}>{row.opt}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Real Re-Solved MILP Relative Modal-Tariff Robustness (±20%) */}
      <div className="card" data-testid="milp-robustness-card">
        <div className="card-head">
          <div>
            <h3 className="card-title">
              <ShieldCheck size={14} /> Устойчивость MILP (относительные ±20% шоки тарифов)
            </h3>
            <div className="card-sub">
              {robCons
                ? "Перерасчёт HiGHS MILP при разнонаправленных сдвигах тарифов (лихтеровка / зимник / река / авиа)"
                : "Оценка диапазона стоимости при изменении тарифов"}
            </div>
          </div>
          {robCons && (
            <span className={`badge ${bothRobust ? "badge-success" : "badge-warning"} mono`}>
              <Check size={12} /> {bothRobust ? "ROBUST" : "SENSITIVE"}
              {bothInvariant ? " · структура инвариантна" : ` · сдвигов: ${changedAll.length}`}
            </span>
          )}
        </div>

        {compare.baseline_scenario.explain_basis === "decision_point_plan" && (
        <div className="card-sub" data-testid="explain-basis-note">
          Объяснения (контрфактуалы, устойчивость тарифов, теневые цены) посчитаны для разового плана на{" "}
          {compare.baseline_scenario.explain_as_of_date ?? "дату решения"}
          {compare.baseline_scenario.explain_base_cost_mln_rub != null
            ? ` стоимостью ${compare.baseline_scenario.explain_base_cost_mln_rub.toLocaleString("ru-RU", { maximumFractionDigits: 1 })} млн ₽`
            : ""}
          , а не для итога ежедневной ретроспективы.
        </div>
      )}

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Граница перерасчёта MILP (±20%)</th>
                <th className="num-col">{consLabelShort}</th>
                <th className="num-col">{baseLabelShort}</th>
                <th>Метка</th>
              </tr>
            </thead>
            <tbody>
              {robCons && robBase ? (
                <>
                  <tr>
                    <td>Нижняя граница стоимости (относ. шоки −{Math.round(robCons.tariff_shift_pct)}%)</td>
                    <td className="mono num-col">{fmt(robCons.cost_minus_shift_mln_rub)} млн ₽</td>
                    <td className="mono num-col">{fmt(robBase.cost_minus_shift_mln_rub)} млн ₽</td>
                    <td><span className="badge badge-MODEL">MODEL</span></td>
                  </tr>
                  <tr>
                    <td><strong>Базовые тарифы (0%)</strong></td>
                    <td className="mono num-col best-cell">{fmt(robCons.cost_base_mln_rub)} млн ₽</td>
                    <td className="mono num-col best-cell">{fmt(robBase.cost_base_mln_rub)} млн ₽</td>
                    <td><span className="badge badge-MODEL">MODEL</span></td>
                  </tr>
                  <tr>
                    <td>Верхняя граница стоимости (относ. шоки +{Math.round(robCons.tariff_shift_pct)}%)</td>
                    <td className="mono num-col">{fmt(robCons.cost_plus_shift_mln_rub)} млн ₽</td>
                    <td className="mono num-col">{fmt(robBase.cost_plus_shift_mln_rub)} млн ₽</td>
                    <td><span className="badge badge-MODEL">MODEL</span></td>
                  </tr>
                </>
              ) : (
                <tr>
                  <td><strong>Базовые тарифы (0%)</strong></td>
                  <td className="mono num-col best-cell">{fmt(baseCost)} млн ₽</td>
                  <td className="mono num-col best-cell">{fmt(optCost)} млн ₽</td>
                  <td><span className="badge badge-MODEL">MODEL</span></td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {robCons?.summary_ru && (
          <div className="meta-line" style={{ marginTop: 8 }}>
            {robCons.summary_ru}
          </div>
        )}
        {changedAll.length > 0 && (
          <div className="meta-line mono" style={{ marginTop: 4, color: "var(--status-warning)" }}>
            Изменённые шоки: {Array.from(new Set(changedAll)).join(", ")}
          </div>
        )}
        <div className="meta-line" style={{ marginTop: 8 }}>
          <strong>Фактура 2026:</strong> {f.provenance_notes}
        </div>
      </div>

      {/* 4x5 Forecast -> Solver Sensitivity Matrix (gracefully shown when API provides data) */}
      {sensitivity && (
        <div className="card" data-testid="sensitivity-matrix-card">
          <div className="card-head">
            <div>
              <h3 className="card-title">
                <Grid3X3 size={14} /> Матрица чувствительности: Прогноз → Солвер MILP
              </h3>
              <div className="card-sub">
                Стоимость плана (млн ₽) и авиарейсы при падении уровня × горизонте предупреждения
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", justifyContent: "flex-end" }}>
              {sensitivity.latency_p50_ms != null && (
                <span className="badge badge-quiet mono" style={{ fontSize: 11 }}>
                  p50 {fmt(sensitivity.latency_p50_ms)} мс
                  {sensitivity.latency_p95_ms != null ? ` / p95 ${fmt(sensitivity.latency_p95_ms)} мс` : ""}
                </span>
              )}
              {allZeroGroundings && (
                <span className="badge badge-success mono" style={{ fontSize: 11 }}>
                  0 посадок ({sensitivity.grid.length} расч.)
                </span>
              )}
            </div>
          </div>

          <div className="table-wrap">
            <table className="data-table sensitivity-table">
              <thead>
                <tr>
                  <th>Спад \ Срок</th>
                  {sensitivity.lead_days_values.map((ld) => (
                    <th key={ld} className="num-col mono">
                      {ld} сут
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sensitivity.water_drop_values.map((wd) => (
                  <tr key={wd}>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {fmtWaterDrop(wd)}
                    </td>
                    {sensitivity.lead_days_values.map((ld) => {
                      const cell = sensLookup.get(`${wd}::${ld}`);
                      if (!cell) {
                        return (
                          <td key={ld} className="mono num-col">
                            —
                          </td>
                        );
                      }
                      const intensity = (cell.total_cost_mln_rub - sensMinCost) / sensSpan;
                      const isSevere = intensity > 0.65;
                      const bgAlpha = (0.04 + intensity * 0.16).toFixed(3);
                      const cellBg = isSevere
                        ? `rgba(217, 4, 56, ${bgAlpha})`
                        : `rgba(1, 123, 254, ${bgAlpha})`;
                      return (
                        <td
                          key={ld}
                          className="mono num-col sens-cell"
                          style={{ background: cellBg }}
                          title={`Спад ${fmtWaterDrop(wd)}, за ${ld} сут: ${fmt(cell.total_cost_mln_rub)} млн ₽, ${cell.aviation_flights} авиарейс., лихтеровка ${fmt(cell.lighterage_tons ?? 0)} т, 1-я кат. до льда ${fmt(cell.cat1_timely_pre_freeze_pct ?? 0)}%`}
                        >
                          <div className="sens-cost">{fmt(cell.total_cost_mln_rub)}</div>
                          <div className={`sens-avia ${cell.aviation_flights > 40 ? "high" : ""}`}>
                            {cell.aviation_flights} р.
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Forecast Bias Sensitivity Callout (-45..+30 cm) */}
          {sensitivity.forecast_bias_sensitivity && sensitivity.forecast_bias_sensitivity.length > 0 && (
            <div className="bias-strip" data-testid="forecast-bias-callout">
              <div className="bias-strip-head">
                <strong>Цена ошибки прогноза глубины (FP / FN, −45…+30 см)</strong>
                <span className="badge badge-MODEL">MODEL</span>
              </div>
              <div className="bias-cells">
                {sensitivity.forecast_bias_sensitivity.map((row) => {
                  const isZero = row.bias_cm === 0;
                  const isPenalty = row.delta_cost_mln_rub > 0.5;
                  return (
                    <div
                      key={row.bias_cm}
                      className={`bias-cell ${isZero ? "base" : isPenalty ? "warn" : ""}`}
                    >
                      <span className="mono bias-cm">
                        {row.bias_cm > 0 ? `+${row.bias_cm}` : row.bias_cm < 0 ? `−${Math.abs(row.bias_cm)}` : "0"} см
                      </span>
                      <strong className="mono bias-delta">
                        {isZero ? "База" : `${fmtSigned(row.delta_cost_mln_rub)} млн ₽`}
                      </strong>
                      <span className="mono bias-avia">
                        {row.aviation_flights} р.
                        {(row.groundings ?? 0) > 0 ? " · риск мели" : ""}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </>
  );
}
