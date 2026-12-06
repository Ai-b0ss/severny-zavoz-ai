/**
 * Flat side-view silhouettes of the six transport types; the hull fills left → right up to the
 * honest average load of the voyages: 100 · tons / (capacityTons · voyages). Invalid inputs read
 * «н/д» and leave the silhouette empty — there is deliberately no separate progress bar.
 */
import { useId } from "react";

export type TransportKind = "tanker" | "dryCargo" | "pusherBarge" | "barge" | "truck" | "an26";

export const TRANSPORT_LABEL_RU: Record<TransportKind, string> = {
  tanker: "Танкер",
  dryCargo: "Сухогруз",
  pusherBarge: "Толкач + баржа",
  barge: "Баржа (лихтеровка)",
  truck: "Автозимник",
  an26: "Ан-26",
};

export function averageLoadPct(tons: number, capacityTons: number, voyages: number): number | null {
  if (![tons, capacityTons, voyages].every((v) => Number.isFinite(v))) return null;
  if (tons < 0 || capacityTons <= 0 || voyages <= 0) return null;
  return (100 * tons) / (capacityTons * voyages);
}

/** Silhouettes on a 120×44 canvas, waterline/ground at y≈36. */
const SHAPES: Record<TransportKind, string> = {
  tanker:
    "M4 28 L116 28 L110 38 L12 38 Z M14 24 L86 24 L86 28 L14 28 Z M22 20 L30 20 L30 24 L22 24 Z M44 20 L52 20 L52 24 L44 24 Z M66 20 L74 20 L74 24 L66 24 Z M92 14 L108 14 L108 28 L92 28 Z M96 9 L104 9 L104 14 L96 14 Z",
  dryCargo:
    "M4 27 L116 27 L110 38 L12 38 Z M12 19 L30 19 L30 27 L12 27 Z M33 19 L51 19 L51 27 L33 27 Z M54 19 L72 19 L72 27 L54 27 Z M90 12 L108 12 L108 27 L90 27 Z M95 7 L103 7 L103 12 L95 12 Z M78 14 L80 14 L80 27 L78 27 Z",
  pusherBarge:
    "M2 27 L84 27 L84 38 L6 38 Z M8 21 L78 21 L78 27 L8 27 Z M87 29 L116 29 L113 38 L87 38 Z M95 17 L109 17 L109 29 L95 29 Z M98 10 L106 10 L106 17 L98 17 Z",
  barge: "M4 26 L116 26 L112 38 L8 38 Z M10 20 L110 20 L110 26 L10 26 Z",
  truck:
    "M4 12 L78 12 L78 32 L4 32 Z M80 18 L100 18 L112 26 L112 32 L80 32 Z M98 20 L106 26 L98 26 Z M10 32 a5 5 0 1 0 10 0 a5 5 0 1 0 -10 0 Z M24 32 a5 5 0 1 0 10 0 a5 5 0 1 0 -10 0 Z M62 32 a5 5 0 1 0 10 0 a5 5 0 1 0 -10 0 Z M94 32 a5 5 0 1 0 10 0 a5 5 0 1 0 -10 0 Z",
  an26:
    "M6 22 C6 18 12 16 20 16 L96 16 C106 16 114 19 116 22 C114 25 106 27 96 27 L20 27 C12 27 6 25 6 22 Z M40 12 L76 12 L76 16 L40 16 Z M48 16 L56 16 L56 22 L48 22 Z M62 16 L70 16 L70 22 L62 22 Z M4 22 L14 6 L20 6 L18 18 Z M2 20 L18 20 L18 23 L2 23 Z M52 27 a3 3 0 1 0 6 0 a3 3 0 1 0 -6 0 Z M92 27 a3 3 0 1 0 6 0 a3 3 0 1 0 -6 0 Z",
};

export interface TransportLoadIconProps {
  kind: TransportKind;
  tons: number;
  capacityTons: number | null | undefined;
  voyages: number;
  /** Caption under the silhouette (defaults to the type name). */
  label?: string;
  compact?: boolean;
}

export function TransportLoadIcon({ kind, tons, capacityTons, voyages, label, compact = false }: TransportLoadIconProps) {
  const uid = useId().replace(/:/g, "");
  const pct = capacityTons != null ? averageLoadPct(tons, capacityTons, voyages) : null;
  const fill = pct == null ? 0 : Math.max(0, Math.min(100, pct)) / 100;
  const shape = SHAPES[kind];
  const pctText = pct == null ? "н/д" : `${Math.round(pct)}%`;
  return (
    <figure
      className={`tli ${compact ? "tli-compact" : ""}`}
      data-testid="transport-load-icon"
      data-kind={kind}
      data-load-pct={pct == null ? "nd" : pct.toFixed(1)}
    >
      <svg viewBox="0 0 120 44" role="img" aria-label={`${label ?? TRANSPORT_LABEL_RU[kind]}: средняя загрузка ${pctText}`}>
        <defs>
          <clipPath id={`tli-clip-${uid}`}>
            <path d={shape} />
          </clipPath>
        </defs>
        <path d={shape} className="tli-empty" />
        <g clipPath={`url(#tli-clip-${uid})`}>
          <rect className="tli-fill" x="0" y="0" width="120" height="44" style={{ transform: `scaleX(${fill})` }} />
        </g>
        <path d={shape} className="tli-outline" />
      </svg>
      <figcaption>
        <span className="tli-pct tnum">{pctText}</span>
        <span className="tli-label">{label ?? TRANSPORT_LABEL_RU[kind]}</span>
      </figcaption>
    </figure>
  );
}
