import { useState } from "react";
import { Check, Download, Edit3, RefreshCw, X } from "lucide-react";
import {
  type CounterfactualResponse,
  fmt,
  fmtSigned,
  fmtWaterDrop,
  type ReroutePlan,
  type RerouteRequest,
  scenarioLabelForRegion,
  SEASON_LABEL_RU,
  type SeasonFilter,
} from "../api/client";
import {
  DISPOSITION_LABEL_RU,
  type DispositionStatus,
  makeActionDispositionKeys,
  summarizeDispositions,
  useDispositions,
} from "../utils/dispositions";
import { DecisionProofPanel } from "./DecisionProofPanel";

interface ReroutePanelProps {
  request: RerouteRequest;
  onChangeRequest: (next: RerouteRequest) => void;
  plan: ReroutePlan;
  counterfactuals: CounterfactualResponse | null;
  seasonFilter: SeasonFilter;
  sentinelAvailable?: boolean;
  isFetching: boolean;
  onRefresh: () => void;
}

const LEVER_SHORT: Record<string, string> = {
  no_lighterage: "Лихтеровка (паузка)",
  no_expedite: "Раннее предупреждение",
  no_winter_deferral: "Перенос на автозимник",
  no_partial_load: "Недогруз",
};

function totalTons(value: Record<string, number> | number | null | undefined): string {
  if (value == null) return "—";
  return fmt(typeof value === "number" ? value : Object.values(value).reduce((total, tons) => total + tons, 0));
}

export function ReroutePanel({
  request,
  onChangeRequest,
  plan,
  counterfactuals,
  seasonFilter,
  sentinelAvailable,
  isFetching,
  onRefresh,
}: ReroutePanelProps) {
  const [filter, setFilter] = useState<string>("ALL");
  const { dispositions, setStatus } = useDispositions();
  const s = plan.summary;
  const fm = plan.fleet_metrics;
  const currentScenarioLabel = scenarioLabelForRegion(
    request.scenario,
    sentinelAvailable,
    plan.scenario_label_ru
  );

  const actionDispKeys = makeActionDispositionKeys(plan.region_id, plan.actions);
  const indexedActions = plan.actions.map((action, origIdx) => ({
    action,
    origIdx,
    dispKey: actionDispKeys[origIdx],
  }));
  const filteredActions = indexedActions.filter(({ action: a }) => {
    if (filter === "ALL") return true;
    if (filter === "CAT1") return a.cargo_category === 1;
    if (filter === "CAT2") return a.cargo_category === 2;
    return a.measure_type === filter;
  });

  const levers = counterfactuals?.levers ?? plan.counterfactuals ?? [];
  const cfProvenance = counterfactuals?.provenance ?? plan.summary.provenance ?? "MODEL";
  const maxAbsImpact = Math.max(1, ...levers.map((l) => Math.abs(l.cost_saving_mln_rub)));

  const dispSummary = summarizeDispositions(plan.region_id, plan.actions, dispositions);

  const handleToggleScenario = () => {
    const nextScenario: "baseline" | "optimistic" =
      request.scenario === "optimistic" ? "baseline" : "optimistic";
    const syncedLead =
      nextScenario === "optimistic" && request.early_warning_days === 14
        ? 21
        : nextScenario === "baseline" && request.early_warning_days === 21
          ? 14
          : request.early_warning_days;
    onChangeRequest({
      ...request,
      scenario: nextScenario,
      early_warning_days: syncedLead,
    });
  };

  const handleExportJournalJson = () => {
    const payload = {
      region_id: plan.region_id,
      region_name: plan.region_name,
      scenario_key: request.scenario,
      scenario_label_ru: currentScenarioLabel,
      exported_at_utc: new Date().toISOString(),
      workflow: "detect_explain_recommend_hitl",
      disposition_summary: dispSummary,
      entries: plan.actions.map((a, idx) => {
        const key = actionDispKeys[idx];
        const rec = dispositions[key];
        return {
          ...a,
          dispatcher_status: rec?.status ?? "PENDING",
          dispatcher_status_ru: DISPOSITION_LABEL_RU[rec?.status ?? "PENDING"],
          dispatcher_updated_at: rec?.updatedAt ?? null,
        };
      }),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `dispatch_journal_${plan.region_id}_${request.scenario}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const hasTimelyPreFreeze = s.cat1_timely_pre_freeze_pct != null && s.cat1_timely_pre_freeze_pct > 0;

  return (
    <>
      {/* Simulation levers */}
      <div className="card">
        <div className="card-head">
          <div>
            <h3 className="card-title">Параметры навигации и рычаги MILP</h3>
            <div className="card-sub">
              Находить → объяснять → предлагать · советчик диспетчера (Shadow Mode)
            </div>
          </div>
          <button type="button" className="btn btn-primary btn-xs" onClick={onRefresh}>
            <RefreshCw size={12} className={isFetching ? "spin" : ""} /> Пересчитать
          </button>
        </div>

        <div className="sim-grid">
          <label className="sim-field">
            <span>
              Падение воды: <strong className="mono">{fmtWaterDrop(request.water_drop_cm)}</strong>
            </span>
            <input
              type="range"
              min={0}
              max={80}
              step={5}
              value={request.water_drop_cm}
              aria-label="Дополнительное падение воды, см"
              onChange={(e) => onChangeRequest({ ...request, water_drop_cm: Number(e.target.value) })}
            />
          </label>

          <label className="sim-field">
            <span>
              Заблаговременность: <strong className="mono">{request.early_warning_days} сут</strong>
            </span>
            <input
              type="range"
              min={5}
              max={28}
              step={1}
              value={request.early_warning_days}
              aria-label="Заблаговременность предупреждения, суток"
              onChange={(e) => onChangeRequest({ ...request, early_warning_days: Number(e.target.value) })}
            />
          </label>
        </div>

        <div className="sim-toggles">
          <button
            type="button"
            className={`toggle-chip ${request.scenario === "optimistic" ? "on" : ""}`}
            onClick={handleToggleScenario}
          >
            Сценарий: {currentScenarioLabel}
          </button>
          <button
            type="button"
            className={`toggle-chip ${request.storm_disruption ? "on" : ""}`}
            onClick={() => onChangeRequest({ ...request, storm_disruption: !request.storm_disruption })}
          >
            Шторм {request.storm_disruption ? "вкл" : "выкл"}
          </button>
          <button
            type="button"
            className={`toggle-chip ${request.allow_lighterage ? "on" : ""}`}
            onClick={() => onChangeRequest({ ...request, allow_lighterage: !request.allow_lighterage })}
          >
            Лихтеровка {request.allow_lighterage ? "✓" : "✕"}
          </button>
          <button
            type="button"
            className={`toggle-chip ${request.allow_winter_road ? "on" : ""}`}
            onClick={() => onChangeRequest({ ...request, allow_winter_road: !request.allow_winter_road })}
          >
            Зимник {request.allow_winter_road ? "✓" : "✕"}
          </button>
        </div>
      </div>

      {/* KPIs including honest pre-freeze Cat 1 % and carrier idling savings */}
      <div className="kpi-grid">
        <div className="kpi-card" data-testid="kpi-cat1-card">
          <div className="kpi-label">1-я категория (411-ФЗ)</div>
          <div className="kpi-value ok">
            {hasTimelyPreFreeze ? `${fmt(s.cat1_timely_pre_freeze_pct!)}%` : `${fmt(s.cat1_completion_pct)}%`}
            {hasTimelyPreFreeze && (
              <span className="badge badge-success" style={{ fontSize: 11.5 }}>
                до льда · всего {fmt(s.cat1_completion_pct)}%
              </span>
            )}
          </div>
          <div className="kpi-sub">
            {hasTimelyPreFreeze
              ? `${fmt(s.cat1_timely_pre_freeze_tons ?? 0)} т до льда / ${fmt(s.cat1_delivered_tons)} т с зимником`
              : `${fmt(s.cat1_delivered_tons)} / ${fmt(s.cat1_planned_tons)} т`}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Стоимость плана</div>
          <div className="kpi-value">{fmt(s.total_cost_mln_rub)} млн ₽</div>
          <div className="kpi-sub">
            Итого: {fmt(s.completion_pct)}% ({fmt(s.delivered_tons)} т)
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Лихтеровка и авиамост</div>
          <div className="kpi-value">
            {fmt(s.lighterage_tons)} т / {s.aviation_flights_count} р.
          </div>
          <div className="kpi-sub">
            Авиа: {fmt(s.aviation_tons)} т · зимник: {fmt(s.winter_road_tons)} т
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Простой флота ({fm?.carrier_name ?? "перевозчик"})</div>
          <div className="kpi-value ok">{fm ? fmtSigned(fm.demurrage_saving_mln_rub) : "0"} млн ₽</div>
          <div className="kpi-sub">
            {fm ? (
              <>
                <span>{fmt(fm.saved_vessel_days)} судо-сут · загр. {fm.fleet_load_factor_pct}%</span>
                <span className={`badge badge-${fm.provenance}`}>{fm.provenance}</span>
              </>
            ) : (
              "Себестоимость простоя"
            )}
          </div>
        </div>
      </div>

      {/* Consolidated Single 2x2 Counterfactual Decomposition Deck (with inline sqrt-scaled bars) */}
      {levers.length > 0 && (
        <div className="inverse-deck" data-testid="counterfactual-deck">
          <div className="inverse-deck-head">
            <div className="row-between">
              <h3>Контрфактическая декомпозиция рычагов</h3>
              <span className={`badge badge-${cfProvenance}`}>{cfProvenance}</span>
            </div>
            <div className="card-sub">Вклад каждого рычага в стоимость плана: «−» экономия, «+» удорожание</div>
          </div>
          <div className="cf-cards">
            {levers.map((lv) => {
              const isDisruption = lv.direction === "disruption_cost" || lv.id === "no_storm";
              const costImpact = isDisruption ? lv.cost_saving_mln_rub : -lv.cost_saving_mln_rub;
              const isCostIncrease = costImpact > 0;
              const label = isDisruption ? lv.title_ru : (LEVER_SHORT[lv.id] ?? lv.title_ru);
              // Sqrt scaling keeps smaller levers clearly readable next to winter deferral
              const norm = Math.sqrt(Math.abs(lv.cost_saving_mln_rub) / maxAbsImpact);
              const barPct = Math.min(100, Math.max(12, Math.round(norm * 100)));
              return (
                <div key={lv.id} className="cf-card" title={lv.explanation_ru}>
                  <div className="cf-label">
                    {label}
                    {lv.id === "no_winter_deferral" && (
                      <span className="cf-sub-clarifier"> (ущерб недопоставки 2-й кат. + авиамост 1-й кат.)</span>
                    )}
                  </div>
                  <div className={`cf-val ${isCostIncrease ? "storm" : ""}`}>
                    {fmtSigned(costImpact)} млн ₽
                  </div>
                  <div className="cf-detail">
                    {isDisruption
                      ? `Доп. рейсов: ${lv.avia_flights_saved > 0 ? `+${lv.avia_flights_saved}` : "0"} (${fmt(lv.avia_tons_saved)} т)`
                      : `Спасено рейсов: ${lv.avia_flights_saved} (${fmt(lv.avia_tons_saved)} т)`}
                  </div>
                  <div className="bar-track cf-inline-bar" aria-hidden="true">
                    <div className={`bar-fill ${isCostIncrease ? "storm" : ""}`} style={{ width: `${barPct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Killer Feature #1: HiGHS MILP Decision Proof Matrix, Rejected Measures & Shadow Prices */}
      <DecisionProofPanel plan={plan} />

      {/* Decision Journal (411-FZ + physical draft/return checks + Human-in-the-Loop disposition) */}
      {(plan.already_delivered_tons != null || plan.remaining_demand_tons != null) && <div className="card-sub" style={{ marginBottom: 8 }}>
        На дату решения уже доставлено {totalTons(plan.already_delivered_tons)} т · осталось {totalTons(plan.remaining_demand_tons)} т <span className="badge badge-MODEL">MODEL</span>
      </div>}
      <div className="card" data-testid="decision-journal-card">
        <div className="card-head">
          <div>
            <h3 className="card-title">Журнал решений диспетчера (411-ФЗ)</h3>
            <div className="card-sub mono">
              Принято: {dispSummary.accepted} · Изменено: {dispSummary.modified} · Отклонено: {dispSummary.rejected} · Ожидает: {dispSummary.pending}
            </div>
          </div>
          <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
            {seasonFilter !== "all" && (
              <span className="badge badge-MODEL">Сезон: {SEASON_LABEL_RU[seasonFilter]}</span>
            )}
            <button
              type="button"
              className="btn btn-xs"
              onClick={handleExportJournalJson}
              title="Выгрузить журнал решений диспетчера с отметками HITL в JSON"
            >
              <Download size={12} /> Журнал JSON
            </button>
          </div>
        </div>

        <div className="segmented" style={{ marginBottom: 12, width: "100%", justifyContent: "space-between" }}>
          {[
            ["ALL", "Все"],
            ["CAT1", "1-я кат."],
            ["CAT2", "2-я кат."],
            ["LIGHTERAGE", "Лихтеровка"],
            ["PARTIAL_LOAD", "Недогруз"],
            ["AVIATION_LAST_RESORT", "Авиа"],
          ].map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              className={`seg-btn ${filter === k ? "active" : ""}`}
              style={{ flex: 1, justifyContent: "center" }}
              onClick={() => setFilter(k)}
            >
              {lbl}
            </button>
          ))}
        </div>

        {filteredActions.length === 0 ? (
          <div className="meta-line">По выбранному фильтру мер корректировки нет.</div>
        ) : (
          <div className="action-list">
            {filteredActions.map(({ action: a, origIdx, dispKey }) => {
              const hasDraftCheck = (a.required_draft_cm ?? 0) > 0 && (a.physical_depth_cm ?? 0) > 0;
              const hasReturnCheck = (a.required_empty_draft_cm ?? 0) > 0 && (a.return_depth_cm ?? 0) > 0;
              const dispStatus: DispositionStatus = dispositions[dispKey]?.status ?? "PENDING";

              const toggleDisposition = (target: DispositionStatus) => {
                setStatus(dispKey, dispStatus === target ? "PENDING" : target);
              };

              return (
                <div
                  key={`${a.node_id}-${a.measure_type}-${origIdx}`}
                  className={`action-card disp-${dispStatus.toLowerCase()}`}
                >
                  <div className="row-between">
                    <strong style={{ fontSize: 12.5 }} title={a.measure_type === "PARTIAL_LOAD" ? "Недогруз: судно берёт часть груза, чтобы уменьшить осадку и пройти мелкие участки" : undefined}>{a.measure_type === "PARTIAL_LOAD" ? "Недогруз" : a.measure_label_ru}</strong>
                    <span className="mono" style={{ fontSize: 11.5, fontWeight: 600 }}>
                      {fmt(a.tons)} т · {fmt(a.cost_mln_rub)} млн ₽
                    </span>
                  </div>
                  <div className="meta-line" style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
                    <span className={`badge ${a.cargo_category === 1 ? "badge-success" : "badge-warning"}`}>
                      Кат. {a.cargo_category} (411-ФЗ)
                    </span>
                    <span className="badge badge-quiet">Срок {a.lead_time_days} сут</span>
                    {a.departure_date && <span className="badge badge-quiet">Отправление {a.departure_date}</span>}
                    {a.arrival_date && <span className="badge badge-quiet">Прибытие {a.arrival_date}</span>}
                    {a.load_fraction != null && <span className="badge badge-MODEL" title="Доля вместимости судна, занятая грузом">Загрузка {Math.round(a.load_fraction * 100)}%</span>}
                    {(a.voyages_count ?? 0) > 0 && (
                      <span className="badge badge-quiet mono">{a.voyages_count} рейс.</span>
                    )}
                    {hasDraftCheck && (
                      <span className="badge badge-success mono">
                        <Check size={11} /> {a.physical_depth_cm} ≥ {a.required_draft_cm} см
                      </span>
                    )}
                    {hasReturnCheck && (
                      <span className="badge badge-MODEL mono">
                        Возврат {a.return_depth_cm} ≥ {a.required_empty_draft_cm} см ✓
                      </span>
                    )}
                    <span className={`badge badge-${a.provenance}`}>{a.provenance}</span>
                  </div>
                  <div className="meta-line">{a.explanation_ru}</div>
                  {((a.passage_checks?.length ?? 0) > 0 || (a.return_passage_checks?.length ?? 0) > 0) && <details className="passage-checks"><summary>Проверки участков ({(a.passage_checks?.length ?? 0) + (a.return_passage_checks?.length ?? 0)})</summary><div className="passage-check-list">{a.passage_checks?.map((check, index) => <div key={`out-${check.segment_id}-${index}`}>Туда · {check.segment_id} · {check.date}: p05 {Math.round(check.depth_p05_cm)} см / нужно {Math.round(check.required_cm)} см <span className="badge badge-MODEL">MODEL</span></div>)}{a.return_passage_checks?.map((check, index) => <div key={`back-${check.segment_id}-${index}`}>Обратно · {check.segment_id} · {check.date}: p05 {Math.round(check.depth_p05_cm)} см / нужно {Math.round(check.required_cm)} см <span className="badge badge-MODEL">MODEL</span></div>)}</div></details>}

                  {/* Human-in-the-Loop Disposition Controls */}
                  <div className="hitl-bar" role="group" aria-label={`Статус решения: ${a.measure_label_ru}`}>
                    <span className="hitl-label">
                      Диспетчер: <strong className={`hitl-status-text ${dispStatus.toLowerCase()}`}>{DISPOSITION_LABEL_RU[dispStatus]}</strong>
                    </span>
                    <div className="hitl-actions">
                      <button
                        type="button"
                        className={`hitl-btn accept ${dispStatus === "ACCEPTED" ? "active" : ""}`}
                        aria-pressed={dispStatus === "ACCEPTED"}
                        onClick={() => toggleDisposition("ACCEPTED")}
                      >
                        <Check size={11} /> Принято
                      </button>
                      <button
                        type="button"
                        className={`hitl-btn modify ${dispStatus === "MODIFIED" ? "active" : ""}`}
                        aria-pressed={dispStatus === "MODIFIED"}
                        onClick={() => toggleDisposition("MODIFIED")}
                      >
                        <Edit3 size={11} /> Изменено
                      </button>
                      <button
                        type="button"
                        className={`hitl-btn reject ${dispStatus === "REJECTED" ? "active" : ""}`}
                        aria-pressed={dispStatus === "REJECTED"}
                        onClick={() => toggleDisposition("REJECTED")}
                      >
                        <X size={11} /> Отклонено
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </>
  );
}
