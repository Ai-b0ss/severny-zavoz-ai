import type { ReactNode } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { provHint, provLabel, provTone } from "../../ops/labels";
import { RIVERS, fmtDateLong, type RiverFilter } from "../../ops/model";
import { useOps } from "../../ops/context";

export function Card({
  title,
  action,
  children,
  className = "",
  testId,
  sub,
}: {
  title?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
  testId?: string;
  sub?: ReactNode;
}) {
  return (
    <section className={`ui-card hq-card ${className}`} data-testid={testId}>
      {(title || action) && (
        <header className="hq-card-head">
          <div>
            {title && <h3>{title}</h3>}
            {sub && <p className="hq-card-sub">{sub}</p>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

/** Quiet provenance mark: a coloured dot and a short Russian word; the meaning is in the tooltip. */
export function ProvTag({ p }: { p: string | null | undefined }) {
  if (!p) return null;
  return (
    <span className={`prov-tag prov-t-${provTone(p)}`} title={provHint(p)}>
      <i className="prov-dot" aria-hidden="true" />
      {provLabel(p)}
    </span>
  );
}

export function RiverSelect({ value, onChange }: { value: RiverFilter; onChange: (v: RiverFilter) => void }) {
  return (
    <div className="ui-seg" role="group" aria-label="Фильтр реки" data-testid="hq-river-filter">
      {(["all", ...RIVERS.map((r) => r.key)] as RiverFilter[]).map((k) => (
        <button
          key={k}
          type="button"
          className={`ui-seg-btn ${value === k ? "is-active" : ""}`}
          aria-pressed={value === k}
          data-river={k}
          onClick={() => onChange(k)}
        >
          {k === "all" ? "Все реки" : RIVERS.find((r) => r.key === k)?.label}
        </button>
      ))}
    </div>
  );
}

export function HqHeader({ title, children }: { title: string; children?: ReactNode }) {
  const { filter, setFilter, date } = useOps();
  return (
    <header className="hq-head">
      <h1>{title}</h1>
      <div className="hq-head-tools">
        <RiverSelect value={filter} onChange={setFilter} />
        <span className="hq-date tnum" data-testid="hq-date">
          {date ? fmtDateLong(date) : "дата не выбрана"}
        </span>
        {children}
      </div>
    </header>
  );
}

export function ErrorNote({ text, onRetry }: { text: string; onRetry?: () => void }) {
  return (
    <div className="err-note" role="alert">
      <AlertTriangle size={15} aria-hidden="true" />
      <span>{text}</span>
      {onRetry && (
        <button type="button" className="ui-btn ui-btn-sm" onClick={onRetry}>
          <RefreshCw size={13} aria-hidden="true" /> Повторить
        </button>
      )}
    </div>
  );
}

export function Skeleton({ h = 120 }: { h?: number }) {
  return <div className="skel" style={{ height: h }} aria-busy="true" aria-label="Загрузка" />;
}

export function Kpi({
  label,
  value,
  unit,
  sub,
  prov,
  tone,
  extra,
  hint,
}: {
  label: string;
  value: string;
  unit?: string;
  sub?: ReactNode;
  prov?: string | null;
  tone?: string;
  /** Second line under the number (e.g. the effect of the system plan). */
  extra?: ReactNode;
  hint?: string;
}) {
  return (
    <div className={`kpi ${tone ? `kpi-${tone}` : ""}`} title={hint}>
      <div className="kpi-label">
        <span>{label}</span>
      </div>
      <div className="kpi-value tnum">
        {value}
        {unit && value !== "н/д" && <span className="kpi-unit">{unit}</span>}
      </div>
      {extra && <div className="kpi-extra">{extra}</div>}
      {(sub || prov) && (
        <div className="kpi-foot">
          {sub && <span className="kpi-sub">{sub}</span>}
          <ProvTag p={prov} />
        </div>
      )}
    </div>
  );
}
