import { memo, useCallback, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  Check,
  Download,
  Grid3X3,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import {
  api,
  type Compare2026Response,
  fmt,
  fmtInt,
  fmtSigned,
  fmtWaterDrop,
  type Provenance,
  type SensitivityGridCell,
  scenarioLabelForRegion,
} from "../api/client";
import { humanizePlanText } from "../ops/labels";

interface ComparePanelProps {
  compare: Compare2026Response;
  sentinelAvailable?: boolean;
}

const WF_W = 500;
const WF_H = 236;
const WF_PAD_L = 56;
const WF_PAD_R = 14;
const WF_PAD_T = 28;
const WF_PAD_B = 36;

const WATERFALL_CSS_VARS = [
  "--accent-primary",
  "--status-danger",
  "--status-success",
  "--arctic-cyan",
  "--text-primary",
  "--text-muted",
  "--border-subtle",
] as const;

const SVG_RESPONSIVE_STYLE: React.CSSProperties = {
  width: "100%",
  height: "auto",
  display: "block",
};
const DIFF_TOGGLE_STYLE: React.CSSProperties = { padding: "4px 8px", fontSize: 13 };
const BADGE_SM_STYLE: React.CSSProperties = { fontSize: 12.5 };
const METRIC_LABEL_STYLE: React.CSSProperties = { fontWeight: 600, lineHeight: "15px" };
const PROV_MT_STYLE: React.CSSProperties = { marginTop: 3, fontSize: 12 };
const TH_SUB_STYLE: React.CSSProperties = {
  display: "block",
  fontSize: 12,
  fontWeight: 500,
  color: "var(--text-muted)",
  lineHeight: "13px",
};
const CELL_SUB_STYLE: React.CSSProperties = {
  display: "block",
  fontSize: 12,
  fontWeight: 500,
  color: "var(--text-muted)",
  lineHeight: "13px",
};
const COMPACT_TABLE_STYLE: React.CSSProperties = { fontSize: 13 };
const COMPACT_CELL_PAD: React.CSSProperties = { padding: "6px 6px" };
const META_MT8_STYLE: React.CSSProperties = { marginTop: 8 };
const SENS_BADGES_STYLE: React.CSSProperties = {
  display: "flex",
  gap: 6,
  flexWrap: "wrap",
  justifyContent: "flex-end",
};
const ROW_WD_STYLE: React.CSSProperties = { fontWeight: 600 };
const CARD_CONTAIN_STYLE: React.CSSProperties = { contain: "layout style" };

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

function downloadSvgPng(svgEl: SVGSVGElement | null, filename: string): void {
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
  for (const v of WATERFALL_CSS_VARS) {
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

export const ComparePanel = memo(function ComparePanel({
  compare,
  sentinelAvailable,
}: ComparePanelProps) {
  const [onlyDiff, setOnlyDiff] = useState<boolean>(false);
  const [wfSvg, setWfSvg] = useState<SVGSVGElement | null>(null);

  const sensitivityQuery = useQuery({
    queryKey: ["sensitivity", compare.region_id],
    queryFn: () => api.sensitivity(compare.region_id),
    retry: false,
    staleTime: 60_000,
  });
  const sensitivity = sensitivityQuery.data ?? null;

  const scenarioMeta = useMemo(() => {
    const hasDzz =
      sentinelAvailable ??
      compare.sentinel_available ??
      false;

    return {
      hasDzz,
      consLabelFull: scenarioLabelForRegion(
        "baseline",
        hasDzz,
        compare.baseline_scenario.scenario_label_ru ??
          compare.scenario_labels_ru?.baseline ??
          compare.baseline_scenario_label_ru
      ),
      stressLabelFull: "Стресс (−20% эффекта)",
    };
  }, [compare, sentinelAvailable]);

  const f = compare.as_was_2026;
  const b = compare.baseline_scenario.summary;
  const d = compare.deltas;
  const sq = compare.status_quo_2026 ?? null;

  const baseRefCost = sq ? sq.total_cost_mln_rub : f.estimated_total_cost_mln_rub;
  const stressSavingMln = Number((d.baseline_cost_saving_mln_rub * 0.8).toFixed(1));
  const stressCostMln = Number((baseRefCost - stressSavingMln).toFixed(1));

  // Memoized waterfall chart bars & axis scale (<= 14d baseline + -20% stress)
  const waterfall = useMemo(() => {
    const factCost = baseRefCost;
    const baseCost = b.total_cost_mln_rub;
    const stressCost = stressCostMln;
    const baseDelta = Number((factCost - baseCost).toFixed(1));
    const stressBuffer = Number((stressCost - baseCost).toFixed(1));

    const cols = [
      {
        label: sq ? "Статус-кво" : "Оценка 2026",
        base: 0,
        val: factCost,
        signedDelta: 0,
        color: "var(--status-danger)",
        delta: false,
      },
      {
        label: "Экономия 14с",
        base: Math.min(factCost, baseCost),
        val: Math.abs(baseDelta),
        signedDelta: -baseDelta,
        color: baseDelta >= 0 ? "var(--status-success)" : "var(--status-danger)",
        delta: true,
      },
      {
        label: "Осторожный",
        base: 0,
        val: baseCost,
        signedDelta: 0,
        color: "var(--accent-primary)",
        delta: false,
      },
      {
        label: "Стресс −20%",
        base: Math.min(baseCost, stressCost),
        val: Math.abs(stressBuffer),
        signedDelta: stressBuffer,
        color: stressBuffer >= 0 ? "var(--status-warning, #f59e0b)" : "var(--status-success)",
        delta: true,
      },
      {
        label: "Стресс итог",
        base: 0,
        val: stressCost,
        signedDelta: 0,
        color: "var(--arctic-cyan)",
        delta: false,
      },
    ];

    const { top: maxVal, ticks: yTicks } = niceScale(
      Math.max(factCost, baseCost, stressCost, 1) * 1.08,
      4
    );
    const yFor = (v: number) => WF_PAD_T + ((maxVal - v) / maxVal) * (WF_H - WF_PAD_T - WF_PAD_B);
    const stepW = (WF_W - WF_PAD_L - WF_PAD_R) / cols.length;

    const bars = cols.map((col, idx) => {
      const x = WF_PAD_L + idx * stepW + stepW * 0.16;
      const bw = stepW * 0.68;
      const top = yFor(col.base + col.val);
      const bot = yFor(col.base);
      const bh = Math.max(3, bot - top);
      return {
        label: col.label,
        color: col.color,
        x,
        bw,
        top,
        bh,
        labelVal: col.delta ? fmtSigned(col.signedDelta) : fmt(col.val),
      };
    });

    const tickPositions = yTicks.map((v) => ({ v, y: yFor(v) }));

    return {
      factCost,
      baseCost,
      stressCost,
      bars,
      tickPositions,
      ariaLabel: `Водопад затрат 2026: ${sq ? "статус-кво" : "факт"} ${fmt(factCost)} млн ₽, осторожный (14 сут) ${fmt(baseCost)} млн ₽, стресс −20% ${fmt(stressCost)} млн ₽`,
    };
  }, [sq, baseRefCost, b.total_cost_mln_rub, stressCostMln]);

  // Memoized comparison table rows & provenance
  const compareTable = useMemo(() => {
    const fp = f.field_provenance ?? {};
    const provOf = (key: string, fallback: Provenance): Provenance => fp[key] ?? fallback;
    const aviaFactProv = provOf("emergency_aviation_flights", f.provenance);
    const fleetProv: Provenance = compare.baseline_scenario.fleet_metrics?.provenance ?? "MODEL";
    const idleSaving =
      d.carrier_k1_saving_baseline_mln_rub ?? d.demurrage_saving_baseline_mln_rub ?? 0;
    const budgetK2Saving = d.budget_k2_saving_baseline_mln_rub ?? null;

    const cat1TimelyCons = b.cat1_timely_pre_freeze_pct ?? d.cat1_timely_baseline_pct ?? null;
    const flightsText = `${d.baseline_avia_flights_avoided}`;

    const allRows = [
      {
        metric: "Итоговая стоимость",
        fact: `${fmt(waterfall.factCost)} млн ₽`,
        factSub: undefined as string | undefined,
        base: `${fmt(waterfall.baseCost)} млн ₽`,
        baseSub: undefined as string | undefined,
        stress: `${fmt(waterfall.stressCost)} млн ₽`,
        stressSub: "−20% эффекта" as string | undefined,
        prov: provOf("estimated_total_cost_mln_rub", "MODEL"),
        provLabel: undefined as string | undefined,
        differs: waterfall.factCost !== waterfall.baseCost || waterfall.baseCost !== waterfall.stressCost,
        bestCol: waterfall.baseCost <= waterfall.stressCost ? "base" : "stress",
      },
      {
        metric: sq ? "Экономия vs статус-кво 2026" : "Экономия vs факт 2026",
        fact: "0,0 млн ₽",
        factSub: (sq ? "база статус-кво" : "база факта") as string | undefined,
        base: `${fmtSigned(d.baseline_cost_saving_mln_rub)} млн ₽`,
        baseSub: "14 сут" as string | undefined,
        stress: `${fmtSigned(stressSavingMln)} млн ₽`,
        stressSub: "−20% эффекта" as string | undefined,
        prov: d.provenance,
        provLabel: undefined as string | undefined,
        differs: true,
        bestCol: d.baseline_cost_saving_mln_rub >= stressSavingMln ? "base" : "stress",
      },
      ...(cat1TimelyCons != null
        ? [
            {
              metric: "1-я кат. до ледостава (411-ФЗ)",
              fact: `${fmt(f.river_completion_pct)}%`,
              factSub: "река",
              base: `${fmt(cat1TimelyCons)}%`,
              baseSub: undefined as string | undefined,
              stress: `${fmt(cat1TimelyCons)}%`,
              stressSub: "жёсткий 411-ФЗ" as string | undefined,
              prov: "MODEL" as Provenance,
              provLabel: undefined as string | undefined,
              differs: true,
              bestCol: "base",
            },
          ]
        : []),
      {
        metric: "1-я кат. всего (с зимником)",
        fact: `${fmt(f.river_completion_pct)}%`,
        factSub: "река",
        base: `${fmt(b.cat1_completion_pct)}%`,
        baseSub: undefined as string | undefined,
        stress: `${fmt(b.cat1_completion_pct)}%`,
        stressSub: "жёсткий 411-ФЗ" as string | undefined,
        prov: provOf("river_completion_pct", f.provenance),
        provLabel: undefined as string | undefined,
        differs: true,
        bestCol: "base",
      },
      {
        metric: "Экстренный авиамост",
        fact: `${fmt(f.emergency_aviation_tons)} т`,
        factSub: `${f.emergency_aviation_flights} р.`,
        base: `${fmt(b.aviation_tons)} т`,
        baseSub: `${b.aviation_flights_count} р.`,
        stress: `${fmt(b.aviation_tons)} т`,
        stressSub: `${b.aviation_flights_count} р. · тариф +20%`,
        prov: aviaFactProv,
        provLabel: `${aviaFactProv} / MODEL`,
        differs: f.emergency_aviation_flights !== b.aviation_flights_count,
        bestCol: "base",
      },
      {
        metric: "Лихтеровка (паузка)",
        fact: "0 т",
        factSub: undefined as string | undefined,
        base: `${fmt(b.lighterage_tons)} т`,
        baseSub: undefined as string | undefined,
        stress: `${fmt(b.lighterage_tons)} т`,
        stressSub: undefined as string | undefined,
        prov: b.provenance ?? ("MODEL" as const),
        provLabel: undefined as string | undefined,
        differs: b.lighterage_tons > 0,
        bestCol: "base",
      },
      {
        metric: "План завоза (регион)",
        fact: `${fmt(f.planned_tons)} т`,
        factSub: undefined as string | undefined,
        base: `${fmt(b.total_planned_tons)} т`,
        baseSub: undefined as string | undefined,
        stress: `${fmt(b.total_planned_tons)} т`,
        stressSub: undefined as string | undefined,
        prov: provOf("planned_tons", f.provenance),
        provLabel: undefined as string | undefined,
        differs: false,
        bestCol: "",
      },
    ];

    return { aviaFactProv, fleetProv, idleSaving, budgetK2Saving, flightsText, allRows };
  }, [compare, sq, f, b, d, waterfall.factCost, waterfall.baseCost, waterfall.stressCost, stressSavingMln]);

  const visibleCompareRows = useMemo(
    () => (onlyDiff ? compareTable.allRows.filter((r) => r.differs) : compareTable.allRows),
    [compareTable.allRows, onlyDiff]
  );

  // Memoized MILP robustness metrics (strictly baseline <= 14d)
  const robustness = useMemo(() => {
    const robCons = compare.baseline_scenario.robustness ?? null;
    const isRobust = robCons?.status === "ROBUST";
    const isInvariant = Boolean(robCons?.allocation_invariant);
    const changedAll = [...(robCons?.changed_scenarios ?? [])];
    const uniqueChanged = Array.from(new Set(changedAll));
    return { robCons, isRobust, isInvariant, changedCount: changedAll.length, uniqueChanged };
  }, [compare.baseline_scenario.robustness]);

  // Memoized sensitivity lookup Map & intensity bounds (strictly <= 14 days lead time)
  const sensMeta = useMemo(() => {
    if (!sensitivity) return null;
    const visibleLeadDays = sensitivity.lead_days_values.filter((ld) => ld <= 14);
    const lookup = new Map<string, SensitivityGridCell>();
    let minCost = Infinity;
    let maxCost = -Infinity;
    let allZeroGroundings = true;
    let visibleCellCount = 0;
    for (const cell of sensitivity.grid) {
      if (cell.early_warning_days > 14) continue;
      lookup.set(`${cell.water_drop_cm}::${cell.early_warning_days}`, cell);
      visibleCellCount += 1;
      if (cell.total_cost_mln_rub < minCost) minCost = cell.total_cost_mln_rub;
      if (cell.total_cost_mln_rub > maxCost) maxCost = cell.total_cost_mln_rub;
      if ((cell.groundings ?? 0) !== 0) allZeroGroundings = false;
    }
    const safeMin = Number.isFinite(minCost) ? minCost : 0;
    const safeMax = Number.isFinite(maxCost) ? maxCost : 1;
    return {
      visibleLeadDays,
      visibleCellCount,
      lookup,
      minCost: safeMin,
      span: Math.max(0.1, safeMax - safeMin),
      allZeroGroundings,
    };
  }, [sensitivity]);

  const handleToggleOnlyDiff = useCallback(() => setOnlyDiff((v) => !v), []);
  const handleDownloadPng = useCallback(() => {
    downloadSvgPng(wfSvg, `waterfall_${compare.region_id}.png`);
  }, [wfSvg, compare.region_id]);
  const handleRetrySensitivity = useCallback(() => {
    void sensitivityQuery.refetch();
  }, [sensitivityQuery]);

  return (
    <>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Экономия: {scenarioMeta.consLabelFull}</div>
          <div
            className={`kpi-value tabular-nums ${
              d.baseline_cost_saving_mln_rub >= 0 ? "ok" : "danger"
            }`}
          >
            {fmtSigned(d.baseline_cost_saving_mln_rub)} млн ₽
          </div>
          <div className="kpi-sub">
            <span className={`badge badge-${d.provenance}`}>{d.provenance}</span>{" "}
            {sq ? "против статус-кво 2026" : "против факта 2026"}
            {compareTable.budgetK2Saving != null && (
              <> · К2: {fmtSigned(compareTable.budgetK2Saving)} млн</>
            )}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Экономия: {scenarioMeta.stressLabelFull}</div>
          <div
            className={`kpi-value tabular-nums ${
              stressSavingMln >= 0 ? "ok" : "danger"
            }`}
          >
            {fmtSigned(stressSavingMln)} млн ₽
          </div>
          <div className="kpi-sub tabular-nums">
            {scenarioMeta.hasDzz ? (
              <>
                <span className="badge badge-dzz">ДЗЗ</span> ≤14 сут · стресс −20%
              </>
            ) : (
              <>
                <span className="badge badge-MODEL">MODEL</span> ≤14 сут · стресс −20%
              </>
            )}
          </div>
        </div>
        <div className="kpi-card" data-testid="kpi-saved-flights-card">
          <div className="kpi-label">Спасено авиарейсов</div>
          <div className="kpi-value tabular-nums">
            {compareTable.flightsText}
            <span className="badge badge-MODEL" style={BADGE_SM_STYLE}>
              MODEL
            </span>
          </div>
          <div className="kpi-sub tabular-nums">
            <span>
              из {f.emergency_aviation_flights} р. 2026 ({fmt(f.emergency_aviation_tons)} т)
            </span>
            <span className={`badge badge-${compareTable.aviaFactProv}`}>
              {compareTable.aviaFactProv}
            </span>
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Простой флота (К1 перевозчик)</div>
          <div
            className={`kpi-value tabular-nums ${compareTable.idleSaving >= 0 ? "ok" : "danger"}`}
          >
            {fmtSigned(compareTable.idleSaving)} млн ₽
          </div>
          <div className="kpi-sub">
            <span className={`badge badge-${compareTable.fleetProv}`}>
              {compareTable.fleetProv}
            </span>
            <span>{compare.baseline_scenario.fleet_metrics?.carrier_name ?? "ЛОРП / ЕРП"}</span>
          </div>
        </div>
      </div>

      {/* Custom SVG Cost Savings Waterfall with Cleanly Rounded Y-Ticks */}
      <div className="card" style={CARD_CONTAIN_STYLE}>
        <div className="card-head">
          <h3 className="card-title">Экономия затрат 2026, млн ₽</h3>
          <button type="button" className="btn btn-xs" onClick={handleDownloadPng}>
            <Download size={12} aria-hidden="true" /> PNG
          </button>
        </div>

        <svg
          ref={setWfSvg}
          viewBox={`0 0 ${WF_W} ${WF_H}`}
          style={SVG_RESPONSIVE_STYLE}
          role="img"
          aria-label={waterfall.ariaLabel}
        >
          <title>{waterfall.ariaLabel}</title>
          {waterfall.tickPositions.map(({ v, y }) => (
            <g key={v}>
              <line
                x1={WF_PAD_L}
                y1={y}
                x2={WF_W - WF_PAD_R}
                y2={y}
                stroke="var(--hairline)"
                strokeWidth="1"
              />
              <text
                x={WF_PAD_L - 6}
                y={y + 4}
                textAnchor="end"
                fontSize="11.5"
                fill="var(--text-muted)"
                fontFamily="var(--font-mono)"
              >
                {fmtInt(v)}
              </text>
            </g>
          ))}

          {waterfall.bars.map((bar) => (
            <g key={bar.label}>
              <rect
                x={bar.x}
                y={bar.top}
                width={bar.bw}
                height={bar.bh}
                rx="3"
                fill={bar.color}
              />
              <text
                x={bar.x + bar.bw / 2}
                y={bar.top - 6}
                textAnchor="middle"
                fontSize="12"
                fontWeight="700"
                fill="var(--text-primary)"
                fontFamily="var(--font-mono)"
              >
                {bar.labelVal}
              </text>
              <text
                x={bar.x + bar.bw / 2}
                y={WF_H - 12}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="600"
                fill="var(--text-muted)"
              >
                {bar.label}
              </text>
            </g>
          ))}
        </svg>
      </div>

      {/* Comparison Matrix with "Only differences" toggle & TZ Scenario Headers */}
      <div className="card" style={CARD_CONTAIN_STYLE}>
        <div className="card-head">
          <h3 className="card-title">Факт 2026 и расчётные сценарии</h3>
          <button
            type="button"
            className={`toggle-chip ${onlyDiff ? "on" : ""}`}
            style={DIFF_TOGGLE_STYLE}
            aria-pressed={onlyDiff}
            onClick={handleToggleOnlyDiff}
          >
            Только различия
          </button>
        </div>

        {d.cost_comparison_basis_ru && (
          <div className="card-sub" data-testid="cost-basis-note" style={{ marginBottom: 8 }}>
            {d.cost_comparison_basis_ru}
            {sq?.calibration_vs_fact_ru ? ` ${sq.calibration_vs_fact_ru}` : ""}
          </div>
        )}

        <div
          className="table-wrap"
          tabIndex={0}
          role="region"
          aria-label="Сравнительная таблица: Факт 2026 и расчётные сценарии"
        >
          <table className="data-table" style={COMPACT_TABLE_STYLE}>
            <thead>
              <tr>
                <th scope="col" style={COMPACT_CELL_PAD}>
                  Показатель
                </th>
                <th scope="col" className="num-col" style={COMPACT_CELL_PAD}>
                  {sq ? "Статус-кво" : "Факт"}
                  <span style={TH_SUB_STYLE}>2026</span>
                </th>
                <th
                  scope="col"
                  className="num-col"
                  style={COMPACT_CELL_PAD}
                  title={scenarioMeta.consLabelFull}
                >
                  Осторожн.
                  <span style={TH_SUB_STYLE}>14 сут</span>
                </th>
                <th
                  scope="col"
                  className="num-col"
                  style={COMPACT_CELL_PAD}
                  title={scenarioMeta.stressLabelFull}
                >
                  Стресс
                  <span style={TH_SUB_STYLE}>−20%</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {visibleCompareRows.length === 0 ? (
                <tr>
                  <td colSpan={4}>
                    <div className="state-empty">
                      <div className="state-title">Отличий между сценариями не обнаружено</div>
                    </div>
                  </td>
                </tr>
              ) : (
                visibleCompareRows.map((row) => (
                  <tr key={row.metric}>
                    <td style={COMPACT_CELL_PAD}>
                      <div style={METRIC_LABEL_STYLE}>{row.metric}</div>
                      <span className={`prov-text prov-text-${row.prov}`} style={PROV_MT_STYLE}>
                        {row.provLabel ?? row.prov}
                      </span>
                    </td>
                    <td className="mono tabular-nums num-col" style={COMPACT_CELL_PAD}>
                      <div>{row.fact}</div>
                      {row.factSub && <span style={CELL_SUB_STYLE}>{row.factSub}</span>}
                    </td>
                    <td
                      className={`mono tabular-nums num-col ${
                        row.bestCol === "base" ? "best-cell" : ""
                      }`}
                      style={COMPACT_CELL_PAD}
                    >
                      <div>{row.base}</div>
                      {row.baseSub && <span style={CELL_SUB_STYLE}>{row.baseSub}</span>}
                    </td>
                    <td
                      className={`mono tabular-nums num-col ${
                        row.bestCol === "stress" ? "best-cell" : ""
                      }`}
                      style={COMPACT_CELL_PAD}
                    >
                      <div>{row.stress}</div>
                      {row.stressSub && <span style={CELL_SUB_STYLE}>{row.stressSub}</span>}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Real Re-Solved MILP Relative Modal-Tariff Robustness (±20%) */}
      <div className="card" data-testid="milp-robustness-card" style={CARD_CONTAIN_STYLE}>
        <div className="card-head">
          <div>
            <h3 className="card-title">
              <ShieldCheck size={14} aria-hidden="true" /> Устойчивость MILP (относительные ±20%
              шоки тарифов)
            </h3>
            <div className="card-sub">
              {robustness.robCons
                ? "Перерасчёт HiGHS MILP при разнонаправленных сдвигах тарифов (лихтеровка / зимник / река / авиа)"
                : "Оценка диапазона стоимости при изменении тарифов"}
            </div>
          </div>
          {robustness.robCons && (
            <span
              className={`badge ${
                robustness.isRobust ? "badge-success" : "badge-warning"
              } mono tabular-nums`}
            >
              <Check size={12} aria-hidden="true" />{" "}
              {robustness.isRobust ? "ROBUST" : "SENSITIVE"}
              {robustness.isInvariant
                ? " · структура инвариантна"
                : ` · сдвигов: ${robustness.changedCount}`}
            </span>
          )}
        </div>

        {compare.baseline_scenario.explain_basis === "decision_point_plan" && (
          <div className="card-sub" data-testid="explain-basis-note" style={{ marginBottom: 8 }}>
            Объяснения (контрфактуалы, устойчивость тарифов, теневые цены) посчитаны для разового плана на{" "}
            {compare.baseline_scenario.explain_as_of_date ?? "дату решения"}
            {compare.baseline_scenario.explain_base_cost_mln_rub != null
              ? ` стоимостью ${compare.baseline_scenario.explain_base_cost_mln_rub.toLocaleString("ru-RU", { maximumFractionDigits: 1 })} млн ₽`
              : ""}
            , а не для итога ежедневной ретроспективы.
          </div>
        )}

        <div
          className="table-wrap"
          tabIndex={0}
          role="region"
          aria-label="Устойчивость MILP при шоках тарифов ±20%"
        >
          <table className="data-table" style={COMPACT_TABLE_STYLE}>
            <thead>
              <tr>
                <th scope="col" style={COMPACT_CELL_PAD}>
                  Граница MILP (±20%)
                </th>
                <th
                  scope="col"
                  className="num-col"
                  style={COMPACT_CELL_PAD}
                  title={scenarioMeta.consLabelFull}
                >
                  Осторожн.
                  <span style={TH_SUB_STYLE}>14 сут</span>
                </th>
                <th
                  scope="col"
                  className="num-col"
                  style={COMPACT_CELL_PAD}
                  title="Отклонение от базовых тарифов (0%)"
                >
                  Δ к базе
                  <span style={TH_SUB_STYLE}>0% тариф</span>
                </th>
                <th scope="col" style={COMPACT_CELL_PAD}>
                  Метка
                </th>
              </tr>
            </thead>
            <tbody>
              {robustness.robCons ? (
                <>
                  <tr>
                    <td className="tabular-nums" style={COMPACT_CELL_PAD}>
                      Нижняя граница (шоки −{Math.round(robustness.robCons.tariff_shift_pct)}%)
                    </td>
                    <td className="mono tabular-nums num-col" style={COMPACT_CELL_PAD}>
                      {fmt(robustness.robCons.cost_minus_shift_mln_rub)} млн ₽
                    </td>
                    <td className="mono tabular-nums num-col" style={COMPACT_CELL_PAD}>
                      {fmtSigned(
                        robustness.robCons.cost_minus_shift_mln_rub -
                          robustness.robCons.cost_base_mln_rub
                      )}{" "}
                      млн ₽
                    </td>
                    <td style={COMPACT_CELL_PAD}>
                      <span className="badge badge-MODEL">MODEL</span>
                    </td>
                  </tr>
                  <tr>
                    <td style={COMPACT_CELL_PAD}>
                      <strong>Базовые тарифы (0%)</strong>
                    </td>
                    <td className="mono tabular-nums num-col best-cell" style={COMPACT_CELL_PAD}>
                      {fmt(robustness.robCons.cost_base_mln_rub)} млн ₽
                    </td>
                    <td className="mono tabular-nums num-col best-cell" style={COMPACT_CELL_PAD}>
                      0,0 млн ₽
                    </td>
                    <td style={COMPACT_CELL_PAD}>
                      <span className="badge badge-MODEL">MODEL</span>
                    </td>
                  </tr>
                  <tr>
                    <td className="tabular-nums" style={COMPACT_CELL_PAD}>
                      Верхняя граница (шоки +{Math.round(robustness.robCons.tariff_shift_pct)}%)
                    </td>
                    <td className="mono tabular-nums num-col" style={COMPACT_CELL_PAD}>
                      {fmt(robustness.robCons.cost_plus_shift_mln_rub)} млн ₽
                    </td>
                    <td className="mono tabular-nums num-col" style={COMPACT_CELL_PAD}>
                      {fmtSigned(
                        robustness.robCons.cost_plus_shift_mln_rub -
                          robustness.robCons.cost_base_mln_rub
                      )}{" "}
                      млн ₽
                    </td>
                    <td style={COMPACT_CELL_PAD}>
                      <span className="badge badge-MODEL">MODEL</span>
                    </td>
                  </tr>
                </>
              ) : (
                <tr>
                  <td style={COMPACT_CELL_PAD}>
                    <strong>Базовые тарифы (0%)</strong>
                  </td>
                  <td className="mono tabular-nums num-col best-cell" style={COMPACT_CELL_PAD}>
                    {fmt(waterfall.baseCost)} млн ₽
                  </td>
                  <td className="mono tabular-nums num-col best-cell" style={COMPACT_CELL_PAD}>
                    {fmt(waterfall.stressCost)} млн ₽
                  </td>
                  <td style={COMPACT_CELL_PAD}>
                    <span className="badge badge-MODEL">MODEL</span>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* One compact caption instead of three separate footnotes */}
        <p className="card-caption" style={META_MT8_STYLE}>
          {robustness.robCons?.summary_ru && <>{humanizePlanText(robustness.robCons.summary_ru)} </>}
          {robustness.uniqueChanged.length > 0 && (
            <span className="mono">Изменённые шоки: {robustness.uniqueChanged.join(", ")}. </span>
          )}
          <strong>Фактура 2026:</strong> {f.provenance_notes}
        </p>
      </div>

      {/* 4x5 Forecast -> Solver Sensitivity Matrix with clean loading/error states */}
      {sensitivity && sensMeta ? (
        <div className="card" data-testid="sensitivity-matrix-card" style={CARD_CONTAIN_STYLE}>
          <div className="card-head">
            <div>
              <h3 className="card-title">
                <Grid3X3 size={14} aria-hidden="true" /> Матрица чувствительности: Прогноз и солвер
                MILP
              </h3>
              <div className="card-sub">
                Стоимость плана (млн ₽) и авиарейсы при падении уровня × горизонте предупреждения
              </div>
            </div>
            <div style={SENS_BADGES_STYLE}>
              {sensitivity.latency_p50_ms != null && (
                <span className="badge badge-quiet mono tabular-nums" style={BADGE_SM_STYLE}>
                  p50 {fmt(sensitivity.latency_p50_ms)} мс
                  {sensitivity.latency_p95_ms != null
                    ? ` / p95 ${fmt(sensitivity.latency_p95_ms)} мс`
                    : ""}
                </span>
              )}
              {sensMeta.allZeroGroundings && (
                <span className="badge badge-success mono tabular-nums" style={BADGE_SM_STYLE}>
                  0 посадок ({sensMeta.visibleCellCount} расч.)
                </span>
              )}
            </div>
          </div>

          <div
            className="table-wrap"
            tabIndex={0}
            role="region"
            aria-label="Матрица чувствительности стоимости плана и авиарейсов"
          >
            <table className="data-table sensitivity-table">
              <thead>
                <tr>
                  <th scope="col">Спад \ Срок</th>
                  {sensMeta.visibleLeadDays.map((ld) => (
                    <th key={ld} scope="col" className="num-col mono tabular-nums">
                      {ld} сут
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sensitivity.water_drop_values.map((wd) => (
                  <tr key={wd}>
                    <td className="mono tabular-nums" style={ROW_WD_STYLE}>
                      {fmtWaterDrop(wd)}
                    </td>
                    {sensMeta.visibleLeadDays.map((ld) => {
                      const cell = sensMeta.lookup.get(`${wd}::${ld}`);
                      if (!cell) {
                        return (
                          <td key={ld} className="mono tabular-nums num-col">
                            —
                          </td>
                        );
                      }
                      const intensity = (cell.total_cost_mln_rub - sensMeta.minCost) / sensMeta.span;
                      const isSevere = intensity > 0.65;
                      const bgAlpha = (0.04 + intensity * 0.16).toFixed(3);
                      const cellBg = isSevere
                        ? `rgba(217, 4, 56, ${bgAlpha})`
                        : `rgba(1, 123, 254, ${bgAlpha})`;
                      return (
                        <td
                          key={ld}
                          className="mono tabular-nums num-col sens-cell"
                          style={{ background: cellBg }}
                          title={`Спад ${fmtWaterDrop(wd)}, за ${ld} сут: ${fmt(cell.total_cost_mln_rub)} млн ₽, ${cell.aviation_flights} авиарейс., лихтеровка ${fmt(cell.lighterage_tons ?? 0)} т, 1-я кат. до льда ${fmt(cell.cat1_timely_pre_freeze_pct ?? 0)}%`}
                        >
                          <div className="sens-cost tabular-nums">
                            {fmt(cell.total_cost_mln_rub)}
                          </div>
                          <div
                            className={`sens-avia tabular-nums ${
                              cell.aviation_flights > 40 ? "high" : ""
                            }`}
                          >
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
          {sensitivity.forecast_bias_sensitivity &&
            sensitivity.forecast_bias_sensitivity.length > 0 && (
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
                        <span className="mono tabular-nums bias-cm">
                          {row.bias_cm > 0
                            ? `+${row.bias_cm}`
                            : row.bias_cm < 0
                              ? `−${Math.abs(row.bias_cm)}`
                              : "0"}{" "}
                          см
                        </span>
                        <strong className="mono tabular-nums bias-delta">
                          {isZero ? "База" : `${fmtSigned(row.delta_cost_mln_rub)} млн ₽`}
                        </strong>
                        <span className="mono tabular-nums bias-avia">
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
      ) : sensitivityQuery.isPending ? (
        <div className="card state-loading" aria-busy="true">
          <div className="state-title">Загрузка матрицы чувствительности MILP…</div>
          <div className="skel-block" />
        </div>
      ) : sensitivityQuery.isError ? (
        <div className="card state-error" role="alert">
          <div className="row-between">
            <strong style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <AlertTriangle size={14} aria-hidden="true" /> Не удалось загрузить матрицу
              чувствительности
            </strong>
            <button type="button" className="btn btn-xs" onClick={handleRetrySensitivity}>
              <RefreshCw size={12} aria-hidden="true" /> Повторить
            </button>
          </div>
        </div>
      ) : null}
    </>
  );
});

ComparePanel.displayName = "ComparePanel";
