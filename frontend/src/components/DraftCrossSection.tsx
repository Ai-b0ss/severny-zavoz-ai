import { AlertTriangle, CheckCircle2, Satellite, Waves } from "lucide-react";
import type { ForecastNode } from "../api/client";

interface DraftCrossSectionProps {
  node: ForecastNode;
  liveDepthCm: number;
  periodLabel: string;
}

/**
 * Parametric Engineering SVG Cross-Section (inspired by GoatWhistle/innoglobal SegmentSection).
 * Visually explains why a loaded cargo ship (290/210 cm draft) grounds on the shoal while
 * shallow-draft lighterage (215/130 cm) passes safely — or gets physically blocked below draft.
 */
export function DraftCrossSection({ node, liveDepthCm, periodLabel }: DraftCrossSectionProps) {
  const maxScaleCm = Math.max(node.normal_depth_cm + 50, node.required_loaded_draft_cm + 60, 340);
  const svgW = 440;
  const svgH = 166;
  const topY = 22;
  const bedY = 140;
  const usableH = bedY - topY;

  // Water surface moves down as liveDepthCm drops relative to maxScaleCm
  const surfaceY = bedY - (Math.min(maxScaleCm, liveDepthCm) / maxScaleCm) * usableH;
  const loadedKeelY = surfaceY + (node.required_loaded_draft_cm / maxScaleCm) * usableH;
  const lighterKeelY = surfaceY + (node.lighterage_draft_cm / maxScaleCm) * usableH;

  const loadedPasses = liveDepthCm >= node.required_loaded_draft_cm;
  const lighterPasses = liveDepthCm >= node.lighterage_draft_cm;
  const deficitLoaded = Math.max(0, node.required_loaded_draft_cm - liveDepthCm);
  const clearanceLighter = liveDepthCm - node.lighterage_draft_cm;

  const isSatellite = node.hydropost_status === "ARCHIVED_USE_SENTINEL_AND_OPENMETEO";

  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">
            <Waves size={15} /> Профиль осадки на перекате
          </h3>
          <div className="card-sub">
            {node.limiting_shoal} · период: <strong>{periodLabel}</strong>
          </div>
        </div>
        {isSatellite ? (
          <span className="badge badge-dzz">
            <Satellite size={11} /> ДЗЗ Sentinel-2 / SAR
          </span>
        ) : (
          <span className="badge badge-FACT_2026">Гидропост AllRivers</span>
        )}
      </div>

      <div className="draft-svg-wrap">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="draft-svg" role="img" aria-label="Срез глубины переката и осадки судов">
          <defs>
            <linearGradient id="szWaterGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--accent-primary)" stopOpacity="0.22" />
              <stop offset="100%" stopColor="var(--accent-primary)" stopOpacity="0.06" />
            </linearGradient>
            <pattern id="szBedHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="8" stroke="var(--border-strong)" strokeWidth="1.4" />
            </pattern>
          </defs>

          {/* Sky / air zone */}
          <rect x="0" y="0" width={svgW} height={svgH} fill="transparent" />

          {/* Water body */}
          <rect x="0" y={surfaceY} width={svgW} height={Math.max(0, bedY - surfaceY)} fill="url(#szWaterGrad)" />
          <line x1="0" y1={surfaceY} x2={svgW} y2={surfaceY} stroke="var(--accent-primary)" strokeWidth="2" />

          {/* River bed shoal */}
          <path
            d={`M 0 ${bedY + 4} Q 95 ${bedY - 2}, 220 ${bedY} T 440 ${bedY + 4} L 440 ${svgH} L 0 ${svgH} Z`}
            fill="url(#szBedHatch)"
            stroke="var(--border-strong)"
            strokeWidth="1.5"
          />

          {/* Vessel 1: Standard Loaded Ship */}
          <g>
            <path
              d={`M 52 ${surfaceY - 12} L 154 ${surfaceY - 12} L 146 ${Math.min(bedY + 6, loadedKeelY)} L 60 ${Math.min(bedY + 6, loadedKeelY)} Z`}
              fill={loadedPasses ? "var(--status-success-soft)" : "var(--status-danger-soft)"}
              stroke={loadedPasses ? "var(--status-success)" : "var(--status-danger)"}
              strokeWidth="1.8"
            />
            <rect x="78" y={surfaceY - 22} width="32" height="10" rx="2" fill={loadedPasses ? "var(--status-success)" : "var(--status-danger)"} opacity="0.85" />
            <text x="103" y={surfaceY + 16} textAnchor="middle" fill="var(--text-primary)" fontSize="10" fontWeight="700" fontFamily="var(--font-sans)">
              Судно в грузу
            </text>
            <text x="103" y={surfaceY + 29} textAnchor="middle" fill={loadedPasses ? "var(--status-success)" : "var(--status-danger)"} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)">
              осадка {node.required_loaded_draft_cm} см
            </text>
          </g>

          {/* Vessel 2: Lighterage / Shallow Barge */}
          <g>
            <path
              d={`M 218 ${surfaceY - 9} L 316 ${surfaceY - 9} L 310 ${Math.min(bedY + 10, lighterKeelY)} L 224 ${Math.min(bedY + 10, lighterKeelY)} Z`}
              fill={lighterPasses ? "var(--status-success-soft)" : "var(--status-danger-soft)"}
              stroke={lighterPasses ? "var(--status-success)" : "var(--status-danger)"}
              strokeWidth="1.8"
            />
            <rect x="242" y={surfaceY - 17} width="46" height="8" rx="2" fill={lighterPasses ? "var(--status-warning)" : "var(--status-danger)"} opacity="0.9" />
            <text x="267" y={surfaceY + 15} textAnchor="middle" fill="var(--text-primary)" fontSize="10" fontWeight="700" fontFamily="var(--font-sans)">
              Лихтеровка
            </text>
            <text x="267" y={surfaceY + 28} textAnchor="middle" fill={lighterPasses ? "var(--status-success)" : "var(--status-danger)"} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)">
              осадка {node.lighterage_draft_cm} см
            </text>
          </g>

          {/* Right-side engineering dimension gauge */}
          <g>
            <line x1="364" y1={surfaceY} x2="364" y2={bedY} stroke="var(--text-primary)" strokeWidth="1.3" strokeDasharray="3 2" />
            <line x1="358" y1={surfaceY} x2="370" y2={surfaceY} stroke="var(--text-primary)" strokeWidth="1.5" />
            <line x1="358" y1={bedY} x2="370" y2={bedY} stroke="var(--text-primary)" strokeWidth="1.5" />
            <text x="374" y={(surfaceY + bedY) / 2 - 2} fill="var(--text-primary)" fontSize="12" fontWeight="700" fontFamily="var(--font-mono)">
              {liveDepthCm} см
            </text>
            <text x="374" y={(surfaceY + bedY) / 2 + 11} fill="var(--text-muted)" fontSize="9.5" fontFamily="var(--font-sans)">
              глубина
            </text>
          </g>

          {/* Bed label */}
          <text x="12" y={svgH - 5} fill="var(--text-muted)" fontSize="9.5" fontFamily="var(--font-mono)">
            ДНО ПЕРЕКАТА · НОРМА {node.normal_depth_cm} СМ · ОСАДКА {node.required_loaded_draft_cm} / {node.lighterage_draft_cm} СМ
          </text>
        </svg>

        <div className="draft-verdict-row">
          <span>
            {loadedPasses ? (
              <span className="badge badge-success">
                <CheckCircle2 size={11} /> Судно в грузу проходит
              </span>
            ) : (
              <span className="badge badge-danger">
                <AlertTriangle size={11} /> Посадка на мель (−{deficitLoaded} см)
              </span>
            )}
          </span>
          <span>
            {lighterPasses ? (
              <span className="badge badge-warning">
                <CheckCircle2 size={11} /> Лихтеровка проходит (+{clearanceLighter} см запас)
              </span>
            ) : (
              <span className="badge badge-danger">
                <AlertTriangle size={11} /> Лихтеровка заблокирована ({clearanceLighter} см)
              </span>
            )}
          </span>
        </div>
      </div>
    </div>
  );
}
