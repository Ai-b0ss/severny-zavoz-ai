import { memo, useCallback, useEffect, useMemo, useState } from "react";
import { Check, X } from "lucide-react";
import {
  fmt,
  fmtInt,
  type ForecastNode,
  type MeasureType,
  type RegionForecast,
  type ReroutePlan,
} from "../api/client";
import { fmtDayMonth, horizonDate } from "../utils/horizon";

interface DecisionPassport411Props {
  node: ForecastNode;
  plan: ReroutePlan;
  forecast: RegionForecast;
}

type OptionId = "LIGHTERAGE" | "ACCELERATE_RIVER" | "WINTER_ROAD" | "AVIATION_LAST_RESORT";

const OPTIONS: { id: OptionId; label: string }[] = [
  { id: "LIGHTERAGE", label: "Лихтеровка" },
  { id: "ACCELERATE_RIVER", label: "Ускорение" },
  { id: "WINTER_ROAD", label: "Зимник" },
  { id: "AVIATION_LAST_RESORT", label: "Авиация" },
];

interface OptionRow {
  id: OptionId;
  label: string;
  tons: number;
  onTimeTons: number;
  costMln: number;
  rubPerTon: number | null;
  risk: { level: "ok" | "risk" | "stop"; text: string };
  deadline: string;
  rejected: string | null;
}

type Verdict = "approved" | "rejected";
interface JournalEntry {
  key: string;
  node: string;
  verdict: Verdict;
  at: string;
  plan: string;
}

const JOURNAL_KEY = "sz-dispatch-decisions";

function readJournal(): JournalEntry[] {
  try {
    const raw = JSON.parse(localStorage.getItem(JOURNAL_KEY) ?? "[]");
    return Array.isArray(raw) ? (raw as JournalEntry[]) : [];
  } catch {
    return [];
  }
}

function writeJournal(entries: JournalEntry[]): void {
  try {
    localStorage.setItem(JOURNAL_KEY, JSON.stringify(entries.slice(0, 40)));
  } catch {
    /* private mode: the decision still shows for this session */
  }
}

const isWater = (m: MeasureType) => m === "LIGHTERAGE" || m === "ACCELERATE_RIVER";

/**
 * 411-FZ decision passport for one problem rift: the four delivery alternatives side by side,
 * the reasons the optimiser chose its mix, and the dispatcher's approve / reject verdict.
 */
export const DecisionPassport411 = memo(function DecisionPassport411({ node, plan, forecast }: DecisionPassport411Props) {
  const rows = useMemo<OptionRow[]>(() => {
    const actions = plan.actions.filter((a) => a.node_id === node.node_id);
    const rejected = (plan.rejected_measures ?? []).filter((r) => r.node_id === node.node_id);
    const winterOpen = forecast.predicted_winter_road_open_date ?? forecast.winter_road_open_date;
    return OPTIONS.map(({ id, label }) => {
      const own = actions.filter((a) => a.measure_type === id);
      const tons = own.reduce((s, a) => s + a.tons, 0);
      const costMln = own.reduce((s, a) => s + a.cost_mln_rub, 0);
      const lead = own.reduce((m, a) => Math.max(m, a.lead_time_days), 0);
      // Water and air deliveries land before freeze-up; the winter road only after it opens
      const onTimeTons = id === "WINTER_ROAD" ? 0 : tons;
      const margins = own
        .filter((a) => isWater(a.measure_type) && a.physical_depth_cm != null && a.required_draft_cm != null)
        .map((a) => (a.physical_depth_cm as number) - (a.required_draft_cm as number));
      const minMargin = margins.length ? Math.min(...margins) : null;
      let risk: OptionRow["risk"];
      if (id === "WINTER_ROAD") {
        risk = { level: "risk", text: `зазор ${forecast.dead_gap_days} сут` };
      } else if (id === "AVIATION_LAST_RESORT") {
        risk = { level: tons > 0 ? "risk" : "ok", text: "погода" };
      } else if (minMargin != null) {
        risk = { level: minMargin >= 15 ? "ok" : minMargin >= 0 ? "risk" : "stop", text: `запас ${minMargin} см` };
      } else {
        risk = { level: "stop", text: "не проходит" };
      }
      const deadline =
        id === "WINTER_ROAD"
          ? winterOpen
            ? `с ${winterOpen.slice(8, 10)}.${winterOpen.slice(5, 7)}`
            : "—"
          : tons > 0
            ? `до ${fmtDayMonth(horizonDate(forecast.as_of_date, lead))}`
            : "—";
      const block = rejected.find((r) => r.measure_type === id);
      return {
        id,
        label,
        tons,
        onTimeTons,
        costMln,
        rubPerTon: tons > 0 ? (costMln * 1e6) / tons : null,
        risk,
        deadline,
        rejected: block ? block.reason_ru : null,
      };
    });
  }, [plan, node.node_id, forecast]);

  const reasons = useMemo(() => {
    const out: string[] = [];
    const lighter = rows.find((r) => r.id === "LIGHTERAGE");
    const avia = rows.find((r) => r.id === "AVIATION_LAST_RESORT");
    if (lighter && lighter.tons > 0 && lighter.rubPerTon && avia?.rubPerTon) {
      out.push(
        `Лихтеровка ${fmtInt(lighter.tons)} т в ${fmt(avia.rubPerTon / lighter.rubPerTon)}× дешевле авиамоста за тонну.`
      );
    }
    const p50 = node.forecast_min_depth_cm;
    out.push(
      p50 < node.lighterage_draft_cm
        ? `Базовый прогноз глубины ${p50} см ниже осадки даже мелкосидящей баржи (${node.lighterage_draft_cm} см) — груз уходит на зимник и авиацию.`
        : p50 < node.required_loaded_draft_cm
          ? `Базовый прогноз глубины ${p50} см меньше осадки судна с грузом (${node.required_loaded_draft_cm} см), но достаточен для мелкосидящей баржи (${node.lighterage_draft_cm} см).`
          : `Базовый прогноз глубины ${p50} см не ниже осадки судна с грузом (${node.required_loaded_draft_cm} см) — штатный рейс проходит.`
    );
    const groundings = plan.summary.groundings_count ?? 0;
    out.push(`Возврат порожнём проверен по осторожной оценке глубины — ${groundings} посадок на мель в плане.`);
    return out.slice(0, 3);
  }, [rows, node, plan.summary.groundings_count]);

  const decisionKey = `${plan.region_id}:${node.node_id}:${(plan.plan_sha256 ?? "").slice(0, 12)}`;
  const [journal, setJournal] = useState<JournalEntry[]>(() => readJournal());
  useEffect(() => setJournal(readJournal()), [decisionKey]);
  const current = journal.find((e) => e.key === decisionKey) ?? null;

  const decide = useCallback(
    (verdict: Verdict) => {
      const entry: JournalEntry = {
        key: decisionKey,
        node: node.node_name.split("/")[0].trim(),
        verdict,
        at: new Date().toISOString(),
        plan: (plan.plan_sha256 ?? "").slice(0, 8),
      };
      const next = [entry, ...readJournal().filter((e) => e.key !== decisionKey)];
      writeJournal(next);
      setJournal(next);
    },
    [decisionKey, node.node_name, plan.plan_sha256]
  );

  const recent = journal.filter((e) => e.key.startsWith(`${plan.region_id}:`)).slice(0, 3);

  return (
    <section className="insp-section" data-testid="decision-passport-411" aria-labelledby="dp-title">
      <header className="insp-section-head">
        <h3 id="dp-title" className="insp-title">Паспорт решения 411-ФЗ</h3>
        <span className="insp-sub">{node.node_name.split("(")[0].trim()}</span>
      </header>

      <table className="dp-table">
        <thead>
          <tr>
            <th scope="col">Вариант</th>
            <th scope="col" className="num">В срок, т</th>
            <th scope="col" className="num">млн ₽</th>
            <th scope="col">Риск</th>
            <th scope="col">Срок</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className={r.tons > 0 ? "" : "is-idle"} title={r.rejected ?? undefined}>
              <th scope="row">{r.label}</th>
              <td className="num readout">{r.tons > 0 ? fmtInt(r.onTimeTons) : "—"}</td>
              <td className="num readout">{r.tons > 0 ? fmt(r.costMln) : "—"}</td>
              <td>
                <span className={`dp-risk dp-risk-${r.rejected ? "stop" : r.risk.level}`}>
                  {r.rejected ? "отклонено" : r.risk.text}
                </span>
              </td>
              <td className="readout">{r.deadline}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <ul className="dp-reasons">
        {reasons.map((r) => (
          <li key={r}>{r}</li>
        ))}
      </ul>

      <div className="dp-actions">
        <button
          type="button"
          className={`dp-btn dp-approve ${current?.verdict === "approved" ? "is-set" : ""}`}
          aria-pressed={current?.verdict === "approved"}
          onClick={() => decide("approved")}
          data-testid="passport411-approve"
        >
          <Check size={14} aria-hidden="true" /> Утвердить
        </button>
        <button
          type="button"
          className={`dp-btn dp-reject ${current?.verdict === "rejected" ? "is-set" : ""}`}
          aria-pressed={current?.verdict === "rejected"}
          onClick={() => decide("rejected")}
          data-testid="passport411-reject"
        >
          <X size={14} aria-hidden="true" /> Отклонить
        </button>
      </div>

      {recent.length > 0 && (
        <ol className="dp-journal" aria-label="Журнал решений диспетчера" data-testid="passport411-journal">
          {recent.map((e) => (
            <li key={e.key}>
              <span className={`dp-dot dp-${e.verdict}`} aria-hidden="true" />
              <span className="dp-journal-node">{e.node}</span>
              <span className="dp-journal-verdict">{e.verdict === "approved" ? "утверждено" : "отклонено"}</span>
              <span className="readout dp-journal-time">
                {new Date(e.at).toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" })}
              </span>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
});
