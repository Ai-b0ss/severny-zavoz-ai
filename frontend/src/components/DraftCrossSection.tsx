import { AlertTriangle, Check, Satellite } from "lucide-react";
import type { ForecastNode, NodeRiskProfile } from "../api/client";

interface DraftCrossSectionProps {
  node: ForecastNode;
  liveDepthCm: number;
  periodLabel: string;
  riskProfile?: NodeRiskProfile | null;
}

const DEFAULT_UKC_CM = 15;

/**
 * Parametric engineering SVG cross-section of limiting river shoal depth vs vessel draft.
 * Renders hull draft + hatched UKC (+15 cm) clearance band, optional storm-surge drawdown,
 * TPC barge load ratio, and empty-return passage verification from the MILP risk profile.
 */
export function DraftCrossSection({
  node,
  liveDepthCm,
  periodLabel,
  riskProfile,
}: DraftCrossSectionProps) {
  const ukcCm = DEFAULT_UKC_CM;
  const loadedReqCm = riskProfile?.std_loaded_req_cm ?? node.required_loaded_draft_cm;
  const lighterReqCm = riskProfile?.lgt_loaded_req_cm ?? node.lighterage_draft_cm;
  const loadedHullCm = Math.max(40, loadedReqCm - ukcCm);
  const lighterHullCm = Math.max(30, lighterReqCm - ukcCm);
  const stormSurgeCm = riskProfile?.storm_surge_cm ?? 0;

  const maxScaleCm = Math.max(node.normal_depth_cm + 50, loadedReqCm + 65, 340);
  const svgW = 440;
  const svgH = 178;
  const topY = 24;
  const bedY = 148;
  const usableH = bedY - topY;
  const pxPerCm = usableH / maxScaleCm;

  const surfaceY = bedY - Math.min(maxScaleCm, liveDepthCm) * pxPerCm;
  const surgeDepthCm = Math.max(0, liveDepthCm - stormSurgeCm);
  const surgeY = bedY - Math.min(maxScaleCm, surgeDepthCm) * pxPerCm;

  const loadedHullKeelY = surfaceY + loadedHullCm * pxPerCm;
  const loadedPassKeelY = surfaceY + loadedReqCm * pxPerCm;
  const lighterHullKeelY = surfaceY + lighterHullCm * pxPerCm;
  const lighterPassKeelY = surfaceY + lighterReqCm * pxPerCm;

  const loadedPasses = liveDepthCm >= loadedReqCm;
  const lighterPasses = liveDepthCm >= lighterReqCm;
  const deficitLoaded = Math.max(0, loadedReqCm - liveDepthCm);
  const clearanceLighter = liveDepthCm - lighterReqCm;
  const hullLabelY = Math.min(bedY - 22, surfaceY + 14);

  const isSatellite = node.hydropost_status.includes("SENTINEL");

  // Empty-return check from MILP risk profile
  const returnDepth = riskProfile?.lgt_return_depth_cm ?? null;
  const emptyReq = riskProfile?.lgt_empty_req_cm ?? null;
  const returnPassed =
    returnDepth != null && emptyReq != null ? returnDepth >= emptyReq : null;
  const tpcPct =
    riskProfile != null ? Math.round(riskProfile.tpc_load_ratio * 100) : null;

  return (
    <div className="card" data-testid="draft-cross-section">
      <div className="card-head">
        <div>
          <h3 className="card-title">Профиль осадки и УКЦ на перекате</h3>
          <div className="card-sub">
            {node.limiting_shoal},{" "}
            <span style={{ whiteSpace: "nowrap" }}>{periodLabel}</span>
          </div>
        </div>
        {isSatellite ? (
          <span className="badge badge-dzz">
            <Satellite size={12} /> ДЗЗ Sentinel-2 / SAR
          </span>
        ) : (
          <span className="badge badge-quiet">Гидропост AllRivers</span>
        )}
      </div>

      <div className="draft-svg-wrap">
        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          className="draft-svg"
          role="img"
          aria-label="Срез глубины переката, осадки судов, запаса под килем УКЦ 15 см и сгона"
        >
          <defs>
            <linearGradient id="szWaterGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--accent-primary)" stopOpacity="0.16" />
              <stop offset="100%" stopColor="var(--accent-primary)" stopOpacity="0.05" />
            </linearGradient>
            <pattern
              id="szUkcHatch"
              width="6"
              height="6"
              patternTransform="rotate(45 0 0)"
              patternUnits="userSpaceOnUse"
            >
              <line
                x1="0"
                y1="0"
                x2="0"
                y2="6"
                stroke="var(--status-warning)"
                strokeWidth="1.5"
                strokeOpacity="0.72"
              />
            </pattern>
          </defs>

          <rect x="0" y="0" width={svgW} height={svgH} fill="transparent" />

          {/* Water body */}
          <rect
            x="0"
            y={surfaceY}
            width={svgW}
            height={Math.max(0, bedY - surfaceY)}
            fill="url(#szWaterGrad)"
          />
          <line
            x1="0"
            y1={surfaceY}
            x2={svgW}
            y2={surfaceY}
            stroke="var(--accent-primary)"
            strokeWidth="1.8"
          />

          {/* Optional Storm Surge Drawdown Waterline (legend sits cleanly in top-right air band) */}
          {stormSurgeCm > 0 && surgeY < bedY - 4 && (
            <g>
              <line
                x1="0"
                y1={surgeY}
                x2={348}
                y2={surgeY}
                stroke="var(--status-danger)"
                strokeWidth="1.25"
                strokeDasharray="4 3"
                opacity="0.85"
              />
              <line
                x1="288"
                y1="9"
                x2="306"
                y2="9"
                stroke="var(--status-danger)"
                strokeWidth="1.5"
                strokeDasharray="4 2"
              />
              <text
                x="432"
                y="12"
                textAnchor="end"
                fill="var(--status-danger)"
                fontSize="8.8"
                fontWeight="700"
                fontFamily="var(--font-mono)"
              >
                Штормовой сгон −{stormSurgeCm} см
              </text>
            </g>
          )}

          {/* River bed shoal */}
          <path
            d={`M 0 ${bedY + 4} Q 95 ${bedY - 2}, 220 ${bedY} T 440 ${bedY + 4} L 440 ${svgH} L 0 ${svgH} Z`}
            fill="var(--surface-sunken)"
            stroke="var(--border-strong)"
            strokeWidth="1.2"
          />

          {/* Vessel 1: Standard Loaded Ship + UKC +15 cm hatched band */}
          <g>
            {/* Hatched UKC safety clearance band below hull */}
            <rect
              x="58"
              y={Math.min(bedY + 2, loadedHullKeelY)}
              width="84"
              height={Math.max(3, Math.min(bedY + 8, loadedPassKeelY) - Math.min(bedY + 2, loadedHullKeelY))}
              fill="url(#szUkcHatch)"
              stroke={loadedPasses ? "var(--status-warning)" : "var(--status-danger)"}
              strokeWidth="0.9"
              strokeDasharray="2 2"
            />
            <path
              d={`M 50 ${surfaceY - 12} L 150 ${surfaceY - 12} L 142 ${Math.min(bedY + 2, loadedHullKeelY)} L 58 ${Math.min(bedY + 2, loadedHullKeelY)} Z`}
              fill={loadedPasses ? "var(--status-success-soft)" : "var(--status-danger-soft)"}
              stroke={loadedPasses ? "var(--status-success)" : "var(--status-danger)"}
              strokeWidth="1.8"
            />
            <rect
              x="76"
              y={surfaceY - 21}
              width="30"
              height="9"
              rx="2"
              fill={loadedPasses ? "var(--status-success)" : "var(--status-danger)"}
              opacity="0.85"
            />
            <text
              x="100"
              y={hullLabelY}
              textAnchor="middle"
              fill="var(--text-primary)"
              fontSize="9.8"
              fontWeight="700"
              fontFamily="var(--font-sans)"
            >
              Судно в грузу
            </text>
            <text
              x="100"
              y={hullLabelY + 12}
              textAnchor="middle"
              fill={loadedPasses ? "var(--status-success)" : "var(--status-danger)"}
              fontSize="9.8"
              fontWeight="700"
              fontFamily="var(--font-mono)"
            >
              {loadedHullCm}+{ukcCm} УКЦ = {loadedReqCm} см
            </text>
          </g>

          {/* Vessel 2: Lighterage / Shallow Barge + UKC +15 cm hatched band */}
          <g>
            <rect
              x="218"
              y={Math.min(bedY + 2, lighterHullKeelY)}
              width="86"
              height={Math.max(3, Math.min(bedY + 8, lighterPassKeelY) - Math.min(bedY + 2, lighterHullKeelY))}
              fill="url(#szUkcHatch)"
              stroke={lighterPasses ? "var(--status-warning)" : "var(--status-danger)"}
              strokeWidth="0.9"
              strokeDasharray="2 2"
            />
            <path
              d={`M 212 ${surfaceY - 9} L 310 ${surfaceY - 9} L 304 ${Math.min(bedY + 2, lighterHullKeelY)} L 218 ${Math.min(bedY + 2, lighterHullKeelY)} Z`}
              fill={lighterPasses ? "var(--status-success-soft)" : "var(--status-danger-soft)"}
              stroke={lighterPasses ? "var(--status-success)" : "var(--status-danger)"}
              strokeWidth="1.8"
            />
            <rect
              x="237"
              y={surfaceY - 17}
              width="46"
              height="8"
              rx="2"
              fill={lighterPasses ? "var(--status-warning)" : "var(--status-danger)"}
              opacity="0.9"
            />
            <text
              x="261"
              y={hullLabelY}
              textAnchor="middle"
              fill="var(--text-primary)"
              fontSize="9.8"
              fontWeight="700"
              fontFamily="var(--font-sans)"
            >
              Лихтеровка
            </text>
            <text
              x="261"
              y={hullLabelY + 12}
              textAnchor="middle"
              fill={lighterPasses ? "var(--status-success)" : "var(--status-danger)"}
              fontSize="9.8"
              fontWeight="700"
              fontFamily="var(--font-mono)"
            >
              {lighterHullCm}+{ukcCm} УКЦ = {lighterReqCm} см
            </text>
          </g>

          {/* Right-side engineering dimension gauge */}
          <g>
            <line
              x1="360"
              y1={surfaceY}
              x2="360"
              y2={bedY}
              stroke="var(--text-primary)"
              strokeWidth="1.3"
              strokeDasharray="3 2"
            />
            <line x1="354" y1={surfaceY} x2="366" y2={surfaceY} stroke="var(--text-primary)" strokeWidth="1.5" />
            <line x1="354" y1={bedY} x2="366" y2={bedY} stroke="var(--text-primary)" strokeWidth="1.5" />
            <text
              x="370"
              y={(surfaceY + bedY) / 2 - 2}
              fill="var(--text-primary)"
              fontSize="12"
              fontWeight="700"
              fontFamily="var(--font-mono)"
            >
              {liveDepthCm} см
            </text>
            <text
              x="370"
              y={(surfaceY + bedY) / 2 + 11}
              fill="var(--text-muted)"
              fontSize="9.5"
              fontFamily="var(--font-sans)"
            >
              глубина
            </text>
          </g>

          {/* Bed label */}
          <text x="12" y={svgH - 7} fill="var(--text-muted)" fontSize="9.5" fontFamily="var(--font-mono)">
            Норма {node.normal_depth_cm} см · Проходная (с УКЦ +{ukcCm} см): {loadedReqCm} / {lighterReqCm} см
          </text>
        </svg>

        <div className="draft-verdict-row">
          <span>
            {loadedPasses ? (
              <span className="badge badge-success">
                <Check size={12} /> Судно в грузу проходит
              </span>
            ) : (
              <span className="badge badge-danger">
                <AlertTriangle size={12} /> Посадка на мель (−{deficitLoaded} см)
              </span>
            )}
          </span>
          <span>
            {lighterPasses ? (
              <span className="badge badge-warning">
                <Check size={12} /> Лихтеровка проходит (+{clearanceLighter} см запас)
              </span>
            ) : (
              <span className="badge badge-danger">
                <AlertTriangle size={12} /> Лихтеровка заблокирована (−{Math.abs(clearanceLighter)} см)
              </span>
            )}
          </span>
        </div>

        {/* Physics Engineering Footer from MILP NodeRiskProfile */}
        {riskProfile && (
          <div className="draft-physics-footer mono" data-testid="draft-physics-footer">
            <span className={`badge ${returnPassed ? "badge-success" : "badge-danger"}`}>
              {returnPassed ? <Check size={11} /> : <AlertTriangle size={11} />}
              Обратный порожний проход: {returnDepth} {returnPassed ? "≥" : "<"} {emptyReq} см{" "}
              {returnPassed ? "✓" : "✕"}
            </span>
            {tpcPct != null && (
              <span className="badge badge-quiet">Загрузка (TPC): {tpcPct}%</span>
            )}
            <span className="badge badge-quiet">
              p05/p02: {riskProfile.effective_trough_p05_cm} / {riskProfile.effective_trough_p02_cm} см
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
