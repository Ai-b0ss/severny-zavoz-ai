import { AlertTriangle, CheckCircle2 } from "lucide-react";
import type { ForecastNode, NodeRiskProfile } from "../api/client";

interface DraftCrossSectionProps {
  node: ForecastNode;
  liveDepthCm: number;
  periodLabel: string;
  riskProfile?: NodeRiskProfile | null;
}

const DEFAULT_UKC_CM = 15;

export function DraftCrossSection({
  node,
  liveDepthCm,
  periodLabel,
  riskProfile,
}: DraftCrossSectionProps) {
  const ukcCm = DEFAULT_UKC_CM;
  const loadedReqCm = riskProfile?.std_loaded_req_cm ?? node.required_loaded_draft_cm;
  const lighterReqCm = riskProfile?.lgt_loaded_req_cm ?? node.lighterage_draft_cm;
  const maxCm = Math.max(liveDepthCm, loadedReqCm, lighterReqCm, 320);

  const loadedDiff = liveDepthCm - loadedReqCm;
  const lighterDiff = liveDepthCm - lighterReqCm;
  const loadedPasses = loadedDiff >= 0;
  const lighterPasses = lighterDiff >= 0;

  const pct = (cm: number) => Math.max(4, Math.min(100, Math.round((cm / maxCm) * 100)));
  const depthPct = pct(liveDepthCm);

  const rows = [
    {
      label: "Сухогруз с грузом",
      reqCm: loadedReqCm,
      diff: loadedDiff,
      passes: loadedPasses,
      tone: loadedPasses ? "ok" : "bad",
      status: loadedPasses ? `Проходит (+${Math.round(loadedDiff)} см)` : `Не проходит (${Math.round(loadedDiff)} см)`,
    },
    {
      label: "Мелкосидящая баржа (паузка)",
      reqCm: lighterReqCm,
      diff: lighterDiff,
      passes: lighterPasses,
      tone: lighterPasses ? "ok" : "warn",
      status: lighterPasses ? `Проходит (+${Math.round(lighterDiff)} см)` : `Заблокирована (${Math.round(lighterDiff)} см)`,
    },
  ];

  return (
    <div className="card draft-clean-card" data-testid="draft-cross-section">
      <div className="card-head">
        <div>
          <h3 className="card-title">Проходимость переката</h3>
          <div className="card-sub">
            {node.limiting_shoal} · {periodLabel}
          </div>
        </div>
        <div className={`draft-depth-pill tnum ${!lighterPasses ? "is-bad" : !loadedPasses ? "is-warn" : "is-ok"}`}>
          <strong>{Math.round(liveDepthCm)} см</strong>
          <span>глубина</span>
        </div>
      </div>

      <div className="draft-bars">
        {rows.map((row) => (
          <div key={row.label} className="draft-bar-row">
            <div className="draft-bar-head">
              <span className="draft-bar-name">
                {row.label} <small className="tnum">нужно {Math.round(row.reqCm)} см</small>
              </span>
              <span className={`draft-bar-status is-${row.tone}`}>
                {row.passes ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
                {row.status}
              </span>
            </div>
            <div className="draft-bar-track" aria-hidden="true">
              <div
                className={`draft-bar-fill is-${row.tone}`}
                style={{ width: `${depthPct}%` }}
              />
              <span
                className="draft-bar-req-mark"
                style={{ left: `${pct(row.reqCm)}%` }}
                title={`Требуемая глубина с запасом под килем ${ukcCm} см: ${Math.round(row.reqCm)} см`}
              />
            </div>
          </div>
        ))}
      </div>

      <div className="draft-clean-foot">
        Требуемая глубина уже включает запас под килем {ukcCm} см.
      </div>
    </div>
  );
}
