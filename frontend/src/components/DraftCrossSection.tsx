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
 * Scales vertically from live depth and required drafts so open water clearance
 * (depth - draft) beneath passing vessels is visibly proportional and unambiguous.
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

  // Scale tightly to active live depth & loaded draft so clearance (depth - draft) is crisp
  const maxScaleCm = Math.max(liveDepthCm + 28, loadedReqCm + 18, 220);
  const svgW = 440;
  const svgH = 212;
  // Dedicated top header band y=0..52 for storm legend + above-hull vessel labels
  const topY = 54;
  const bedY = 182;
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

  const isSatellite = node.hydropost_status.includes("SENTINEL");

  const returnDepth = riskProfile?.lgt_return_depth_cm ?? null;
  const emptyReq = riskProfile?.lgt_empty_req_cm ?? null;
  const returnPassed =
    returnDepth != null && emptyReq != null ? returnDepth >= emptyReq : null;
  const tpcPct =
    riskProfile != null ? Math.round(riskProfile.tpc_load_ratio * 100) : null;

  const v1CabinTopY = surfaceY - 16;
  const v2CabinTopY = surfaceY - 13;

  // Proportional hull bottoms: grounded ships stop cleanly at riverbed (+2px embed),
  // passing vessels float strictly at their real depth-proportional Y leaving clear blue water below
  const v1HullBottomY = loadedPasses ? loadedHullKeelY : Math.min(bedY + 2, loadedHullKeelY);
  const v1UkcBottomY = loadedPasses ? loadedPassKeelY : Math.min(bedY + 6, loadedPassKeelY);
  const v2HullBottomY = lighterPasses ? lighterHullKeelY : Math.min(bedY + 2, lighterHullKeelY);
  const v2UkcBottomY = lighterPasses ? lighterPassKeelY : Math.min(bedY + 6, lighterPassKeelY);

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
              <stop offset="0%" stopColor="var(--accent-primary)" stopOpacity="0.18" />
              <stop offset="100%" stopColor="var(--accent-primary)" stopOpacity="0.08" />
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

          {/* Dedicated top-right storm surge legend */}
          {stormSurgeCm > 0 && surgeY < bedY - 4 && (
            <g>
              <line
                x1="286"
                y1="9"
                x2="304"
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

          {/* Above-hull clean labels (guaranteed zero overlap with hulls, water, or surge line) */}
          <g>
            <text
              x="100"
              y="23"
              textAnchor="middle"
              fill="var(--text-primary)"
              fontSize="10"
              fontWeight="700"
              fontFamily="var(--font-sans)"
            >
              Судно в грузу
            </text>
            <text
              x="100"
              y="35"
              textAnchor="middle"
              fill={loadedPasses ? "var(--status-success)" : "var(--status-danger)"}
              fontSize="9.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
            >
              {loadedHullCm}+{ukcCm} УКЦ = {loadedReqCm} см
            </text>
            {v1CabinTopY > 40 && (
              <line
                x1="100"
                y1="39"
                x2="100"
                y2={v1CabinTopY - 2}
                stroke="var(--border-strong)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
            )}
          </g>

          <g>
            <text
              x="258"
              y="23"
              textAnchor="middle"
              fill="var(--text-primary)"
              fontSize="10"
              fontWeight="700"
              fontFamily="var(--font-sans)"
            >
              Лихтеровка
            </text>
            <text
              x="258"
              y="35"
              textAnchor="middle"
              fill={lighterPasses ? "var(--status-success)" : "var(--status-danger)"}
              fontSize="9.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
            >
              {lighterHullCm}+{ukcCm} УКЦ = {lighterReqCm} см
            </text>
            {v2CabinTopY > 40 && (
              <line
                x1="258"
                y1="39"
                x2="258"
                y2={v2CabinTopY - 2}
                stroke="var(--border-strong)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
            )}
          </g>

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

          {/* Dashed storm-surge drawdown line */}
          {stormSurgeCm > 0 && surgeY < bedY - 4 && (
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
          )}

          {/* Flat clean riverbed line (no curve bulging into vessel clearance gap) */}
          <rect
            x="0"
            y={bedY}
            width={svgW}
            height={svgH - bedY}
            fill="var(--surface-sunken)"
          />
          <line
            x1="0"
            y1={bedY}
            x2={svgW}
            y2={bedY}
            stroke="var(--border-strong)"
            strokeWidth="1.4"
          />

          {/* Vessel 1: Standard Loaded Ship + UKC +15 cm hatched band */}
          <g>
            <rect
              x="58"
              y={v1HullBottomY}
              width="84"
              height={Math.max(2, v1UkcBottomY - v1HullBottomY)}
              fill="url(#szUkcHatch)"
              stroke={loadedPasses ? "var(--status-warning)" : "var(--status-danger)"}
              strokeWidth="0.9"
              strokeDasharray="2 2"
            />
            <path
              d={`M 50 ${surfaceY - 8} L 150 ${surfaceY - 8} L 142 ${v1HullBottomY} L 58 ${v1HullBottomY} Z`}
              fill={loadedPasses ? "var(--status-success-soft)" : "var(--status-danger-soft)"}
              stroke={loadedPasses ? "var(--status-success)" : "var(--status-danger)"}
              strokeWidth="1.8"
            />
            <rect
              x="85"
              y={v1CabinTopY}
              width="30"
              height="8"
              rx="2"
              fill={loadedPasses ? "var(--status-success)" : "var(--status-danger)"}
              opacity="0.88"
            />
            {!loadedPasses && (
              <line
                x1="54"
                y1={bedY}
                x2="146"
                y2={bedY}
                stroke="var(--status-danger)"
                strokeWidth="2.4"
              />
            )}
          </g>

          {/* Vessel 2: Lighterage / Shallow Barge + proportional UKC + visible open water clearance */}
          <g>
            <rect
              x="215"
              y={v2HullBottomY}
              width="86"
              height={Math.max(2, v2UkcBottomY - v2HullBottomY)}
              fill="url(#szUkcHatch)"
              stroke={lighterPasses ? "var(--status-warning)" : "var(--status-danger)"}
              strokeWidth="0.9"
              strokeDasharray="2 2"
            />
            <path
              d={`M 209 ${surfaceY - 6} L 307 ${surfaceY - 6} L 301 ${v2HullBottomY} L 215 ${v2HullBottomY} Z`}
              fill={lighterPasses ? "var(--status-success-soft)" : "var(--status-danger-soft)"}
              stroke={lighterPasses ? "var(--status-success)" : "var(--status-danger)"}
              strokeWidth="1.8"
            />
            <rect
              x="235"
              y={v2CabinTopY}
              width="46"
              height="7"
              rx="2"
              fill={lighterPasses ? "var(--status-warning)" : "var(--status-danger)"}
              opacity="0.9"
            />
            {/* Open-water clearance bracket between UKC bottom and riverbed when passing */}
            {lighterPasses && clearanceLighter > 0 && bedY - v2UkcBottomY >= 3 && (
              <g>
                <line
                  x1="312"
                  y1={v2UkcBottomY}
                  x2="312"
                  y2={bedY}
                  stroke="var(--status-success)"
                  strokeWidth="1.4"
                />
                <line x1="308" y1={v2UkcBottomY} x2="316" y2={v2UkcBottomY} stroke="var(--status-success)" strokeWidth="1.2" />
                <line x1="308" y1={bedY} x2="316" y2={bedY} stroke="var(--status-success)" strokeWidth="1.2" />
                <text
                  x="319"
                  y={Math.min(bedY - 2, (v2UkcBottomY + bedY) / 2 + 3)}
                  fill="var(--status-success)"
                  fontSize="8.8"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                >
                  +{clearanceLighter}
                </text>
              </g>
            )}
          </g>

          {/* Right-side engineering dimension gauge */}
          <g>
            <line
              x1="364"
              y1={surfaceY}
              x2="364"
              y2={bedY}
              stroke="var(--text-primary)"
              strokeWidth="1.3"
              strokeDasharray="3 2"
            />
            <line x1="358" y1={surfaceY} x2="370" y2={surfaceY} stroke="var(--text-primary)" strokeWidth="1.5" />
            <line x1="358" y1={bedY} x2="370" y2={bedY} stroke="var(--text-primary)" strokeWidth="1.5" />
            <text
              x="374"
              y={(surfaceY + bedY) / 2 - 2}
              fill="var(--text-primary)"
              fontSize="12"
              fontWeight="700"
              fontFamily="var(--font-mono)"
            >
              {liveDepthCm} см
            </text>
            <text
              x="374"
              y={(surfaceY + bedY) / 2 + 11}
              fill="var(--text-muted)"
              fontSize="9.5"
              fontFamily="var(--font-sans)"
            >
              глубина
            </text>
          </g>

          {/* Bed label */}
          <text x="12" y={svgH - 10} fill="var(--text-muted)" fontSize="9.5" fontFamily="var(--font-mono)">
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

        {/* Honest Physics Engineering Footer from MILP NodeRiskProfile */}
        <div className="draft-physics-footer mono" data-testid="draft-physics-footer">
          <span className="badge badge-quiet">
            Солвер проверяет гружёный ход и порожний возврат по p05 на дату прохода участка
          </span>
          {riskProfile && (
            <>
              <span className={`badge ${returnPassed ? "badge-success" : "badge-danger"}`}>
                {returnPassed ? <Check size={11} /> : <AlertTriangle size={11} />}
                Возврат порожнём: {returnDepth} {returnPassed ? "≥" : "<"} {emptyReq} см{" "}
                {returnPassed ? "✓" : "✕"}
              </span>
              {tpcPct != null && (
                <span className="badge badge-quiet">Загрузка (TPC): {tpcPct}%</span>
              )}
              <span className="badge badge-quiet">
                p05/p02: {riskProfile.effective_trough_p05_cm} / {riskProfile.effective_trough_p02_cm} см
              </span>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
