import { memo, useMemo, useState } from "react";
import type { ForecastNode, NodeRiskProfile } from "../api/client";
import {
  HORIZON_DAYS,
  PASS_LABEL_RU,
  UKC_CM,
  dailyBand,
  fleetProfiles,
  horizonDate,
  passStatus,
  type PassStatus,
} from "../utils/horizon";

interface PassabilityMatrixProps {
  node: ForecastNode;
  risk: NodeRiskProfile | null;
  asOf: string | null;
  day: number;
  shiftCm: number;
  onDayChange: (day: number) => void;
}

const DAYS = Array.from({ length: HORIZON_DAYS + 1 }, (_, d) => d);
const MONTHS = ["янв", "фев", "мар", "апр", "мая", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"];
/** Column captions every 7 days keep the dates readable at any card width. */
const LABEL_STEP = 7;

const STATUS_TEXT: Record<PassStatus, string> = { ok: "Проходит", risk: "Проходит с риском", stop: "Не проходит" };

function dayMonth(d: Date | null): string {
  return d ? `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}` : "—";
}

/**
 * Navigation-window calendar: fleet profiles × forecast days. A cell is a status colour; the
 * hover card spells out the date, the forecast depth, the clearance under the keel and the verdict.
 */
export const PassabilityMatrix = memo(function PassabilityMatrix({
  node,
  risk,
  asOf,
  day,
  shiftCm,
  onDayChange,
}: PassabilityMatrixProps) {
  const profiles = useMemo(() => fleetProfiles(node, risk), [node, risk]);
  const bands = useMemo(() => DAYS.map((d) => dailyBand(node, d, shiftCm)), [node, shiftCm]);
  const cells = useMemo(() => profiles.map((p) => DAYS.map((d) => passStatus(p, bands[d]))), [profiles, bands]);
  const [tip, setTip] = useState<{ row: number; d: number } | null>(null);
  const today = bands[day] ?? bands[0];
  const dayName = day === 0 ? "Сегодня" : dayMonth(horizonDate(asOf, day));

  const tipData = (() => {
    if (!tip) return null;
    const p = profiles[tip.row];
    const b = bands[tip.d];
    const depth = p.basis === "p50" ? b.p50 : b.p05;
    const draft = p.requiredCm - UKC_CM;
    return { p, depth, keel: depth - draft, status: cells[tip.row][tip.d], date: dayMonth(horizonDate(asOf, tip.d)) };
  })();

  return (
    <section className="insp-section pm-v9" data-testid="passability-matrix" aria-label="Окна навигации по профилям флота">
      <p className="pm-intro">
        {node.limiting_shoal} · запас под килем <span className="tnum">{UKC_CM} см</span> уже учтён в требуемой глубине
      </p>

      <div className="pm-grid" role="grid" aria-label="Матрица проходимости судов по дням горизонта" onMouseLeave={() => setTip(null)}>
        <div className="pm-row pm-head" role="row">
          <span className="pm-label" role="columnheader">
            Профиль судна
          </span>
          {DAYS.map((d) => (
            <button
              key={d}
              type="button"
              role="columnheader"
              className={`pm-day ${d === day ? "is-active" : ""} ${d % LABEL_STEP === 0 ? "has-label" : ""}`}
              aria-pressed={d === day}
              aria-label={`${dayMonth(horizonDate(asOf, d))}${d === 0 ? " (дата расчёта)" : ""}`}
              title={dayMonth(horizonDate(asOf, d))}
              onClick={() => onDayChange(d)}
            >
              {d % LABEL_STEP === 0 ? <span className="pm-day-text">{dayMonth(horizonDate(asOf, d))}</span> : <span className="pm-day-tick" aria-hidden="true" />}
            </button>
          ))}
        </div>
        {profiles.map((p, row) => (
          <div key={p.id} className="pm-row" role="row" data-profile={p.id}>
            <span className="pm-label" role="rowheader" title={`Нужно не меньше ${p.requiredCm} см (осадка + запас под килем)`}>
              <span className="pm-name">{p.label}</span>
              <span className="pm-draft tnum">{p.requiredCm} см</span>
            </span>
            {DAYS.map((d) => {
              const status: PassStatus = cells[row][d];
              const active = tip?.row === row && tip?.d === d;
              return (
                <span
                  key={d}
                  role="gridcell"
                  className={`pm-cell pm-${status} ${d === day ? "is-active" : ""} ${active ? "is-hover" : ""}`}
                  data-status={status}
                  aria-label={`${p.label}, ${dayMonth(horizonDate(asOf, d))}: ${PASS_LABEL_RU[status]}`}
                  onMouseEnter={() => setTip({ row, d })}
                  onClick={() => onDayChange(d)}
                />
              );
            })}
          </div>
        ))}
        {tip && tipData && (
          <div
            className="chart-tip pm-tip"
            role="status"
            style={{
              left: `calc(var(--pm-label-w) + (100% - var(--pm-label-w)) * ${(tip.d + 0.5) / DAYS.length})`,
              top: `${(tip.row + 1) * 30 - 6}px`,
              transform: tip.d > DAYS.length / 2 ? "translateX(calc(-100% - 12px))" : "translateX(12px)",
            }}
          >
            <strong>
              {tipData.date} · {tipData.p.label}
            </strong>
            <span className="tip-row">
              Прогноз глубины: <b className="tnum">{tipData.depth} см</b>
              <span className="muted">{tipData.p.basis === "p50" ? "(базовый)" : "(с запасом)"}</span>
            </span>
            <span className="tip-row">
              Нужно: <b className="tnum">{tipData.p.requiredCm} см</b>
            </span>
            <span className="tip-row">
              Запас под килем:{" "}
              <b className="tnum">{tipData.keel >= 0 ? `${tipData.keel} см` : `не хватает ${Math.abs(tipData.keel)} см`}</b>
            </span>
            <span className={`tip-verdict is-${tipData.status === "ok" ? "ok" : tipData.status === "risk" ? "warn" : "critical"}`}>{STATUS_TEXT[tipData.status]}</span>
          </div>
        )}
      </div>

      <div className="pm-foot">
        <span className="pm-legend">
          <i className="pm-swatch pm-ok" /> Проходит <i className="pm-swatch pm-risk" /> С риском <i className="pm-swatch pm-stop" /> Не проходит
        </span>
        <span className="pm-readout" data-testid="pm-readout">
          {dayName}: прогноз <b className="tnum">{today.p50} см</b> · с запасом <b className="tnum">{today.p05} см</b>
        </span>
      </div>
    </section>
  );
});
