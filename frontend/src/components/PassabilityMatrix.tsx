import { memo, useMemo } from "react";
import type { ForecastNode, NodeRiskProfile } from "../api/client";
import {
  HORIZON_DAYS,
  PASS_LABEL_RU,
  UKC_CM,
  depthAt,
  fleetProfiles,
  fmtDayMonth,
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

/**
 * Navigation-window calendar: fleet profiles × forecast days. A cell is a status colour only;
 * the exact depth and draft live in its tooltip and in the readout row under the grid.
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
  const bands = useMemo(() => DAYS.map((d) => depthAt(node, d, shiftCm)), [node, shiftCm]);
  const cells = useMemo(
    () => profiles.map((p) => DAYS.map((d) => passStatus(p, bands[d]))),
    [profiles, bands]
  );
  const today = bands[day] ?? bands[0];

  return (
    <section className="insp-section" data-testid="passability-matrix" aria-labelledby="pm-title">
      <header className="insp-section-head">
        <h3 id="pm-title" className="insp-title">Окна навигации</h3>
        <span className="insp-sub">
          {node.limiting_shoal} · запас под килем <span className="readout">{UKC_CM} см</span>
        </span>
      </header>

      <div className="pm-grid" role="grid" aria-label="Матрица проходимости судов по дням горизонта">
        <div className="pm-row pm-head" role="row">
          <span className="pm-label" role="columnheader">
            Профиль
          </span>
          {DAYS.map((d) => (
            <button
              key={d}
              type="button"
              role="columnheader"
              className={`pm-day readout ${d === day ? "is-active" : ""}`}
              aria-pressed={d === day}
              aria-label={`День ${d}: ${fmtDayMonth(horizonDate(asOf, d))}`}
              onClick={() => onDayChange(d)}
            >
              {d % 7 === 0 ? fmtDayMonth(horizonDate(asOf, d)).slice(0, 2) : ""}
            </button>
          ))}
        </div>
        {profiles.map((p, row) => (
          <div key={p.id} className="pm-row" role="row" data-profile={p.id}>
            <span className="pm-label" role="rowheader" title={`Нужно ≥ ${p.requiredCm} см по ${p.basis}`}>
              <span className="pm-name">{p.label}</span>
              <span className="pm-draft readout">{p.requiredCm}</span>
            </span>
            {DAYS.map((d) => {
              const status: PassStatus = cells[row][d];
              const b = bands[d];
              const depth = p.basis === "p50" ? b.p50 : b.p05;
              return (
                <span
                  key={d}
                  role="gridcell"
                  className={`pm-cell pm-${status} ${d === day ? "is-active" : ""}`}
                  data-status={status}
                  title={`${fmtDayMonth(horizonDate(asOf, d))} · ${p.label}: ${PASS_LABEL_RU[status]} — ${p.basis} ${depth} см / нужно ${p.requiredCm} см`}
                  aria-label={`${p.label}, день ${d}: ${PASS_LABEL_RU[status]}`}
                />
              );
            })}
          </div>
        ))}
      </div>

      <div className="pm-foot">
        <span className="pm-legend">
          <i className="pm-swatch pm-ok" /> Норма <i className="pm-swatch pm-risk" /> Риск <i className="pm-swatch pm-stop" /> Стоп
        </span>
        <span className="pm-readout">
          Д+<span className="readout">{day}</span> · p50 <span className="readout">{today.p50} см</span> · p05{" "}
          <span className="readout">{today.p05} см</span>
        </span>
      </div>
    </section>
  );
});
