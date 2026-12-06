import { useEffect, useMemo, useRef, useState } from "react";
import { CalendarDays, ChevronLeft, ChevronRight } from "lucide-react";
import { YEAR_END, YEAR_START, fmtDateLong } from "../../ops/model";

const MONTHS_NOM = ["Январь", "Февраль", "Март", "Апрель", "Май", "Июнь", "Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь", "Декабрь"];
const WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"];

const pad = (n: number) => String(n).padStart(2, "0");
const isoOf = (y: number, m: number, d: number) => `${y}-${pad(m + 1)}-${pad(d)}`;

/** Month grid (Monday first): null cells pad the first week. */
function monthCells(y: number, m: number): Array<string | null> {
  const first = new Date(Date.UTC(y, m, 1)).getUTCDay(); // 0 = Sunday
  const lead = (first + 6) % 7;
  const days = new Date(Date.UTC(y, m + 1, 0)).getUTCDate();
  const cells: Array<string | null> = Array.from({ length: lead }, () => null);
  for (let d = 1; d <= days; d += 1) cells.push(isoOf(y, m, d));
  while (cells.length % 7) cells.push(null);
  return cells;
}

/**
 * The HQ date chip: a click opens a month calendar, a day click sets the date for the whole app
 * (map, HQ tabs, alerts). The navigation year bounds the choice.
 */
export function DatePicker({ value, onChange }: { value: string | null; onChange: (iso: string) => void }) {
  const [open, setOpen] = useState(false);
  const base = value ?? YEAR_START;
  const [view, setView] = useState(() => ({ y: Number(base.slice(0, 4)), m: Number(base.slice(5, 7)) - 1 }));
  const rootRef = useRef<HTMLDivElement | null>(null);

  // Opening always shows the month of the current date
  useEffect(() => {
    if (open) setView({ y: Number(base.slice(0, 4)), m: Number(base.slice(5, 7)) - 1 });
  }, [open, base]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const cells = useMemo(() => monthCells(view.y, view.m), [view]);
  const minY = Number(YEAR_START.slice(0, 4));
  const minM = Number(YEAR_START.slice(5, 7)) - 1;
  const maxY = Number(YEAR_END.slice(0, 4));
  const maxM = Number(YEAR_END.slice(5, 7)) - 1;
  const canPrev = view.y > minY || (view.y === minY && view.m > minM);
  const canNext = view.y < maxY || (view.y === maxY && view.m < maxM);
  const shift = (d: number) =>
    setView((v) => {
      const m = v.m + d;
      return { y: v.y + Math.floor(m / 12), m: ((m % 12) + 12) % 12 };
    });

  return (
    <div className="date-picker" ref={rootRef}>
      <button
        type="button"
        className="hq-date tnum"
        data-testid="hq-date"
        aria-haspopup="dialog"
        aria-expanded={open}
        title="Выбрать дату"
        onClick={() => setOpen((v) => !v)}
      >
        <CalendarDays size={16} aria-hidden="true" />
        {value ? fmtDateLong(value) : "Выбрать дату"}
      </button>
      {open && (
        <div className="date-pop ui-card" role="dialog" aria-label="Выбор даты" data-testid="date-picker">
          <div className="date-pop-head">
            <button type="button" className="ui-icon-btn" onClick={() => shift(-1)} disabled={!canPrev} aria-label="Предыдущий месяц">
              <ChevronLeft size={16} aria-hidden="true" />
            </button>
            <strong data-testid="date-picker-month">
              {MONTHS_NOM[view.m]} {view.y}
            </strong>
            <button type="button" className="ui-icon-btn" onClick={() => shift(1)} disabled={!canNext} aria-label="Следующий месяц">
              <ChevronRight size={16} aria-hidden="true" />
            </button>
          </div>
          <div className="date-grid" role="grid">
            {WEEKDAYS.map((w) => (
              <span key={w} className="date-wd" role="columnheader">
                {w}
              </span>
            ))}
            {cells.map((iso, i) =>
              iso ? (
                <button
                  key={iso}
                  type="button"
                  role="gridcell"
                  className={`date-day tnum ${iso === value ? "is-selected" : ""}`}
                  aria-selected={iso === value}
                  aria-label={fmtDateLong(iso)}
                  disabled={iso < YEAR_START || iso > YEAR_END}
                  data-date={iso}
                  onClick={() => {
                    onChange(iso);
                    setOpen(false);
                  }}
                >
                  {Number(iso.slice(8, 10))}
                </button>
              ) : (
                <span key={`e${i}`} />
              )
            )}
          </div>
        </div>
      )}
    </div>
  );
}
