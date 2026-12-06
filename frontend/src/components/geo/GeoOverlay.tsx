import { useMemo, useState } from "react";
import {
  CalendarClock,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  LayoutDashboard,
  Plane,
  Ship,
  Truck,
  Waves,
} from "lucide-react";
import type { MapCompareMode, MapLayerMode } from "../ArcticMap";
import {
  RISK_META,
  RISK_ORDER,
  RIVERS,
  YEAR_END,
  YEAR_START,
  addDays,
  diffDays,
  fmtDate,
  fmtDateLong,
  fmtDateShort,
  type ForecastScrubber,
  type RiskStatus,
  type RiverFilter,
  type RiverKey,
  type ScrubberSegment,
} from "../../ops/model";

const DAYS_IN_YEAR = diffDays(YEAR_START, YEAR_END) + 1;
const MONTHS = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"];

export function RiskDot({ status, size = 10 }: { status: RiskStatus; size?: number }) {
  return <span className={`risk-dot risk-${status}`} style={{ width: size, height: size }} aria-hidden="true" />;
}

export function RiskBadge({ status, label }: { status: RiskStatus; label?: string }) {
  return (
    <span className={`risk-badge risk-${status}`} data-risk={status}>
      <RiskDot status={status} size={8} />
      {label ?? RISK_META[status].short}
    </span>
  );
}

/* ------------------------------------------------------------ top bar */

export function GeoTopBar({
  filter,
  onRiver,
  projection,
  onProjection,
  onOpenHq,
  riverStatus,
}: {
  filter: RiverFilter;
  onRiver: (k: RiverKey) => void;
  projection: "globe" | "mercator";
  onProjection: (p: "globe" | "mercator") => void;
  onOpenHq: () => void;
  riverStatus: Record<RiverKey, RiskStatus>;
}) {
  return (
    <div className="geo-topbar" role="toolbar" aria-label="Панель Геоинформационного центра">
      <button type="button" className="ui-btn ui-btn-primary" onClick={onOpenHq} data-testid="open-hq-btn">
        <LayoutDashboard size={15} aria-hidden="true" />
        <span>Оперативный штаб</span>
      </button>
      <div className="ui-seg" role="group" aria-label="Проекция карты">
        {(
          [
            ["globe", "3D", "Глобус Арктики"],
            ["mercator", "2D", "Плоская карта Sentinel-2"],
          ] as const
        ).map(([p, label, hint]) => (
          <button
            key={p}
            type="button"
            className={`ui-seg-btn ${projection === p ? "is-active" : ""}`}
            aria-pressed={projection === p}
            title={hint}
            data-testid={`projection-${label}`}
            onClick={() => onProjection(p)}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="ui-seg geo-rivers" role="group" aria-label="Быстрый переход к реке">
        {RIVERS.map((r) => (
          <button
            key={r.key}
            type="button"
            className={`ui-seg-btn ${filter === r.key ? "is-active" : ""}`}
            aria-pressed={filter === r.key}
            data-testid={`river-btn-${r.key}`}
            data-region={r.regionId}
            onClick={() => onRiver(r.key)}
            title={`${r.label}: ${RISK_META[riverStatus[r.key]].label}`}
          >
            <RiskDot status={riverStatus[r.key]} size={8} />
            {r.label}
          </button>
        ))}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------ legend */

export function GeoLegend({ layer, onLayer }: { layer: MapLayerMode; onLayer: (l: MapLayerMode) => void }) {
  const [open, setOpen] = useState(() => typeof window === "undefined" || window.innerWidth > 640);
  return (
    <section className={`geo-legend ui-card ${open ? "is-open" : ""}`} aria-label="Легенда карты" data-testid="geo-legend">
      <button type="button" className="geo-legend-head" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <span>Легенда</span>
        <ChevronUp size={14} className="geo-legend-chev" aria-hidden="true" />
      </button>
      {open && (
        <div className="geo-legend-body">
          <ul className="legend-list">
            {RISK_ORDER.map((s) => (
              <li key={s}>
                <RiskDot status={s} />
                <span>{RISK_META[s].label}</span>
              </li>
            ))}
          </ul>
          <ul className="legend-list legend-list-2">
            <li>
              <span className="legend-river" aria-hidden="true" />
              <span>Анализируемые реки: Яна, Н. Тунгуска, Индигирка</span>
            </li>
            <li>
              <span className="alert-pin-static risk-critical" aria-hidden="true">
                !
              </span>
              <span>Алерт на выбранную дату</span>
            </li>
            <li className="legend-fleet">
              <span title="Речные суда">
                <Ship size={14} aria-hidden="true" /> Суда
              </span>
              <span title="Баржи и лихтеры">
                <Waves size={14} aria-hidden="true" /> Баржи
              </span>
              <span title="Автозимник">
                <Truck size={14} aria-hidden="true" /> Авто
              </span>
              <span title="Авиамост Ан-26">
                <Plane size={14} aria-hidden="true" /> Авиа
              </span>
            </li>
          </ul>
          <div className="ui-seg ui-seg-sm" role="group" aria-label="Слой карты" data-testid="map-layer-switcher">
            {(
              [
                ["milp_flows", "Потоки"],
                ["disruption_risk", "Риск"],
                ["sar_shoals", "Отмели ДЗЗ"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                className={`ui-seg-btn ${layer === id ? "is-active" : ""}`}
                aria-pressed={layer === id}
                data-testid={`layer-btn-${id}`}
                onClick={() => onLayer(id)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

/* ------------------------------------------------------------ timeline */

export interface TimelineDomain {
  label: string;
  scrubber: ForecastScrubber | undefined;
}

const pctOf = (iso: string) => (diffDays(YEAR_START, iso) / (DAYS_IN_YEAR - 1)) * 100;

function segmentLabel(seg: ScrubberSegment | null, asOf: string | null, date: string): string {
  if (!seg) return "";
  if (seg.kind === "forecast" && asOf) return `Горизонт плана Д+${diffDays(asOf, date)} от ${fmtDateShort(asOf)} · выпуск ML v3 от ${fmtDateShort(date)}`;
  return `Выпуск ML v3 от ${fmtDateShort(date)} · Д+1`;
}

export function GeoTimeline({
  date,
  onDate,
  domains,
  activeSegment,
  asOf,
  mapMode,
  onMapMode,
}: {
  date: string;
  onDate: (d: string) => void;
  domains: TimelineDomain[];
  activeSegment: ScrubberSegment | null;
  asOf: string | null;
  mapMode: MapCompareMode;
  onMapMode: (m: MapCompareMode) => void;
}) {
  const dayIdx = diffDays(YEAR_START, date);
  const windows = useMemo(
    () =>
      domains.flatMap((d) =>
        (d.scrubber?.segments ?? []).map((s) => ({ ...s, owner: d.label }))
      ),
    [domains]
  );
  const minFrom = windows.length ? windows.reduce((a, s) => (s.date_from < a ? s.date_from : a), windows[0].date_from) : null;
  const maxTo = windows.length ? windows.reduce((a, s) => (s.date_to > a ? s.date_to : a), windows[0].date_to) : null;
  const noData = !activeSegment;
  const step = (d: number) => {
    const next = addDays(date, d);
    if (next >= YEAR_START && next <= YEAR_END) onDate(next);
  };
  return (
    <section className="geo-timeline ui-card" aria-label="Таймлайн 2026" data-testid="geo-timeline">
      <div className="tl-row tl-head">
        <div className="tl-date">
          <CalendarClock size={16} aria-hidden="true" />
          <strong className="tnum" data-testid="timeline-date">
            {fmtDateLong(date)}
          </strong>
          {noData ? (
            <span className="risk-badge risk-unknown" data-testid="no-data-badge" role="status">
              <RiskDot status="unknown" size={8} />
              Нет данных за эту дату
            </span>
          ) : (
            <span className="tl-seg-label" data-testid="timeline-segment">
              {segmentLabel(activeSegment, asOf, date)}
            </span>
          )}
        </div>
        <div className="tl-actions">
          <button type="button" className="ui-icon-btn" onClick={() => step(-1)} aria-label="Предыдущий день" title="Предыдущий день" data-testid="tl-prev">
            <ChevronLeft size={16} />
          </button>
          <button type="button" className="ui-icon-btn" onClick={() => step(1)} aria-label="Следующий день" title="Следующий день" data-testid="tl-next">
            <ChevronRight size={16} />
          </button>
          <button
            type="button"
            className="ui-btn ui-btn-sm"
            disabled={!asOf}
            onClick={() => asOf && onDate(asOf)}
            title="Перейти к дате выпуска прогноза"
            data-testid="tl-asof"
          >
            Дата расчёта
          </button>
          <div className="ui-seg ui-seg-sm" role="group" aria-label="Режим маршрутов">
            <button
              type="button"
              className={`ui-seg-btn ${mapMode === "fact" ? "is-active" : ""}`}
              aria-pressed={mapMode === "fact"}
              data-mode="fact"
              onClick={() => onMapMode("fact")}
            >
              Факт / Статус-кво
            </button>
            <button
              type="button"
              className={`ui-seg-btn ${mapMode === "plan" ? "is-active" : ""}`}
              aria-pressed={mapMode === "plan"}
              data-mode="plan"
              onClick={() => onMapMode("plan")}
            >
              План системы
            </button>
          </div>
        </div>
      </div>
      <div className="tl-track-wrap">
        <div className="tl-track" aria-hidden="true">
          {windows.map((w) => (
            <span
              key={`${w.owner}-${w.period}`}
              className={`tl-window ${w.kind === "forecast" ? "is-forecast" : ""}`}
              style={{ left: `${pctOf(w.date_from)}%`, width: `${Math.max(0.4, pctOf(w.date_to) - pctOf(w.date_from))}%` }}
              title={`${w.owner}: ${w.period} ${fmtDate(w.date_from)}–${fmtDate(w.date_to)}`}
            />
          ))}
        </div>
        <input
          type="range"
          className="tl-range"
          min={0}
          max={DAYS_IN_YEAR - 1}
          step={1}
          value={dayIdx}
          onChange={(e) => onDate(addDays(YEAR_START, Number(e.target.value)))}
          aria-label="Дата 2026 года"
          aria-valuetext={fmtDateLong(date)}
          data-testid="timeline-slider"
        />
        <div className="tl-months" aria-hidden="true">
          {MONTHS.map((m, i) => (
            <span key={m} style={{ left: `${pctOf(`2026-${String(i + 1).padStart(2, "0")}-01`)}%` }}>
              {m}
            </span>
          ))}
        </div>
      </div>
      <div className="tl-foot">
        <span>
          Окно данных: {minFrom && maxTo ? `${fmtDate(minFrom)} — ${fmtDate(maxTo)}` : "н/д"}
          {domains.length > 1 ? " (объединение бассейнов)" : ""}
        </span>
        <span className="tl-key">
          <i className="tl-key-obs" /> ежедневные выпуски ML <i className="tl-key-fc" /> горизонт плана 14 сут
        </span>
      </div>
    </section>
  );
}
