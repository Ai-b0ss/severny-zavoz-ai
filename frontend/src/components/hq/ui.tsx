import type { ReactNode } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { RIVERS, alertActiveOn, nodeMatchesFilter, regionIdsFor, type RiverFilter } from "../../ops/model";
import { useOps } from "../../ops/context";
import { HQ_TAB_META, hqGroupForTab } from "../shell/SideNav";
import { DatePicker } from "./DatePicker";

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

/**
 * Data-origin marks (fact / model / assumption) are technical meta-captions: the interface does not
 * show them. Kept as a no-op so call sites stay simple.
 */
export function ProvTag(_props: { p: string | null | undefined }) {
  return null;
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
  const { filter, setFilter, date, setDate, tab, setTab, alerts, alertStates, journal } = useOps();
  const group = hqGroupForTab(tab);
  const regionIds = regionIdsFor(filter);
  const openAlerts = alerts.filter(
    (a) =>
      regionIds.includes(a.regionId) &&
      (filter === "all" || !a.river || nodeMatchesFilter(a.river, filter)) &&
      date &&
      alertActiveOn(a, date) &&
      alertStates[a.id]?.status !== "resolved"
  ).length;
  const journalCount = journal.length;

  return (
    <div className="hq-head-wrap">
      <header className="hq-head">
        <div className="hq-head-title">
          <h1>{group.tabs.length > 1 ? group.label : title}</h1>
        </div>
        <div className="hq-head-tools">
          <RiverSelect value={filter} onChange={setFilter} />
          <DatePicker value={date} onChange={setDate} />
          {children}
        </div>
      </header>
      {group.tabs.length > 1 && (
        <nav className="hq-subtabs" role="tablist" aria-label={group.label}>
          {group.tabs.map((childTab) => {
            const meta = HQ_TAB_META[childTab];
            const Icon = meta.icon;
            const active = tab === childTab;
            const badge =
              childTab === "alerts" && openAlerts > 0
                ? openAlerts
                : childTab === "journal" && journalCount > 0
                  ? journalCount
                  : null;
            return (
              <button
                key={childTab}
                type="button"
                role="tab"
                aria-selected={active}
                className={`hq-subtab ${active ? "is-active" : ""}`}
                onClick={() => setTab(childTab)}
                data-testid={`nav-tab-${childTab}`}
              >
                <Icon size={15} aria-hidden="true" />
                <span>{meta.label}</span>
                {badge !== null && (
                  <span className={`hq-subtab-badge tnum ${childTab === "alerts" ? "is-alert" : ""}`}>{badge}</span>
                )}
              </button>
            );
          })}
        </nav>
      )}
    </div>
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
  prov: _prov,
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
      {sub && (
        <div className="kpi-foot">
          <span className="kpi-sub">{sub}</span>
        </div>
      )}
    </div>
  );
}
