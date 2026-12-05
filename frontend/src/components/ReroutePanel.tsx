import { useState } from "react";
import { Check, RefreshCw } from "lucide-react";
import {
  type CounterfactualResponse,
  fmt,
  fmtSigned,
  type ReroutePlan,
  type RerouteRequest,
  SEASON_LABEL_RU,
  type SeasonFilter,
} from "../api/client";

interface ReroutePanelProps {
  request: RerouteRequest;
  onChangeRequest: (next: RerouteRequest) => void;
  plan: ReroutePlan;
  counterfactuals: CounterfactualResponse | null;
  seasonFilter: SeasonFilter;
  isFetching: boolean;
  onRefresh: () => void;
}

const LEVER_SHORT: Record<string, string> = {
  no_lighterage: "Лихтеровка (паузка)",
  no_expedite: "Раннее предупреждение",
  no_winter_deferral: "Перенос на автозимник",
};

export function ReroutePanel({
  request,
  onChangeRequest,
  plan,
  counterfactuals,
  seasonFilter,
  isFetching,
  onRefresh,
}: ReroutePanelProps) {
  const [filter, setFilter] = useState<string>("ALL");
  const s = plan.summary;
  const fm = plan.fleet_metrics;

  const filteredActions = plan.actions.filter((a) => {
    if (filter === "ALL") return true;
    if (filter === "CAT1") return a.cargo_category === 1;
    if (filter === "CAT2") return a.cargo_category === 2;
    return a.measure_type === filter;
  });

  const maxAbsImpact = Math.max(
    1,
    ...(counterfactuals?.levers.map((l) => Math.abs(l.cost_saving_mln_rub)) ?? [1])
  );

  return (
    <>
      {/* Simulation levers */}
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Параметры навигации и рычаги</h3>
          <button type="button" className="btn btn-primary btn-xs" onClick={onRefresh}>
            <RefreshCw size={12} className={isFetching ? "spin" : ""} /> Пересчитать
          </button>
        </div>

        <div className="sim-grid">
          <label className="sim-field">
            <span>
              Падение воды: <strong className="mono">−{request.water_drop_cm} см</strong>
            </span>
            <input
              type="range"
              min={0}
              max={80}
              step={5}
              value={request.water_drop_cm}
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
              onChange={(e) => onChangeRequest({ ...request, early_warning_days: Number(e.target.value) })}
            />
          </label>
        </div>

        <div className="sim-toggles">
          <button
            type="button"
            className={`toggle-chip ${request.scenario === "optimistic" ? "on" : ""}`}
            onClick={() =>
              onChangeRequest({
                ...request,
                scenario: request.scenario === "optimistic" ? "baseline" : "optimistic",
              })
            }
          >
            {request.scenario === "optimistic" ? "Сценарий: Оптимист. (+ДЗЗ)" : "Сценарий: Базовый"}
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

      {/* KPIs including v2 LORP/ERP fleet metrics */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">1-я категория (411-ФЗ)</div>
          <div className="kpi-value ok">{s.cat1_completion_pct}%</div>
          <div className="kpi-sub">
            {fmt(s.cat1_delivered_tons)} / {fmt(s.cat1_planned_tons)} т
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Стоимость плана</div>
          <div className="kpi-value">{fmt(s.total_cost_mln_rub)} млн ₽</div>
          <div className="kpi-sub">
            Итого: {s.completion_pct}% ({fmt(s.delivered_tons)} т)
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Лихтеровка и авиамост</div>
          <div className="kpi-value">
            {fmt(s.lighterage_tons)} т / {s.aviation_flights_count} р.
          </div>
          <div className="kpi-sub">
            Авиа: {fmt(s.aviation_tons)} т, зимник: {fmt(s.winter_road_tons)} т
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Демередж ({fm?.carrier_name ?? "флот"})</div>
          <div className="kpi-value ok">{fm ? fmtSigned(fm.demurrage_saving_mln_rub) : "0"} млн ₽</div>
          <div className="kpi-sub">
            {fm ? (
              <>
                <span>{fmt(fm.saved_vessel_days)} судо-сут, загрузка {fm.fleet_load_factor_pct}%</span>
                <span className={`badge badge-${fm.provenance}`}>{fm.provenance}</span>
              </>
            ) : (
              "Показатели флота"
            )}
          </div>
        </div>
      </div>

      {/* Unified Counterfactual 2x2 Grid */}
      {counterfactuals && (
        <div className="inverse-deck">
          <div className="inverse-deck-head">
            <div className="row-between">
              <h3>Контрфактический вклад рычагов</h3>
              <span className={`badge badge-${counterfactuals.provenance}`}>{counterfactuals.provenance}</span>
            </div>
            <div className="card-sub">Влияние на стоимость плана: «−» экономия, «+» удорожание</div>
          </div>
          <div className="cf-cards">
            {counterfactuals.levers.map((lv) => {
              const isDisruption = lv.direction === "disruption_cost" || lv.id === "no_storm";
              // Cost impact on total plan: saving reduces cost (-), disruption increases cost (+)
              const costImpact = isDisruption ? lv.cost_saving_mln_rub : -lv.cost_saving_mln_rub;
              const isCostIncrease = costImpact > 0;
              const label = isDisruption ? lv.title_ru : (LEVER_SHORT[lv.id] ?? lv.title_ru);
              return (
                <div key={lv.id} className="cf-card" title={lv.explanation_ru}>
                  <div className="cf-label">{label}</div>
                  <div className={`cf-val ${isCostIncrease ? "storm" : ""}`}>
                    {fmtSigned(costImpact)} млн ₽
                  </div>
                  <div className="cf-detail">
                    {isDisruption
                      ? `Доп. рейсов: ${lv.avia_flights_saved > 0 ? `+${lv.avia_flights_saved}` : "0"} (${fmt(lv.avia_tons_saved)} т)`
                      : `Спасено рейсов: ${lv.avia_flights_saved} (${fmt(lv.avia_tons_saved)} т)`}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Counterfactual Economic Impact Bar Breakdown */}
      {counterfactuals && (
        <div className="card">
          <div className="card-head">
            <h3 className="card-title">Декомпозиция влияния на стоимость</h3>
            <span className={`badge badge-${counterfactuals.provenance}`}>{counterfactuals.provenance}</span>
          </div>
          <div className="bar-list">
            {counterfactuals.levers.map((lv) => {
              const isDisruption = lv.direction === "disruption_cost" || lv.id === "no_storm";
              const costImpact = isDisruption ? lv.cost_saving_mln_rub : -lv.cost_saving_mln_rub;
              const isCostIncrease = costImpact > 0;
              const pct = Math.min(100, Math.max(4, (Math.abs(lv.cost_saving_mln_rub) / maxAbsImpact) * 100));
              const label = isDisruption ? lv.title_ru : (LEVER_SHORT[lv.id] ?? lv.title_ru);
              return (
                <div key={lv.id} className="bar-row" title={lv.explanation_ru}>
                  <div className="bar-row-meta">
                    <span>{label}</span>
                    <strong className="mono" style={{ color: isCostIncrease ? "var(--status-danger)" : "var(--status-success)" }}>
                      {fmtSigned(costImpact)} млн ₽
                    </strong>
                  </div>
                  <div className="bar-track">
                    <div className={`bar-fill ${isCostIncrease ? "storm" : ""}`} style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Decision Journal (411-FZ + physical draft check) */}
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Журнал решений (411-ФЗ)</h3>
          {seasonFilter !== "all" && (
            <span className="badge badge-MODEL">Сезон: {SEASON_LABEL_RU[seasonFilter]}</span>
          )}
        </div>

        <div className="segmented" style={{ marginBottom: 12, width: "100%", justifyContent: "space-between" }}>
          {[
            ["ALL", "Все"],
            ["CAT1", "1-я кат."],
            ["CAT2", "2-я кат."],
            ["LIGHTERAGE", "Лихтеровка"],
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
            {filteredActions.map((a, idx) => {
              const hasDraftCheck = (a.required_draft_cm ?? 0) > 0 && (a.physical_depth_cm ?? 0) > 0;
              return (
                <div key={`${a.node_id}-${a.measure_type}-${idx}`} className="action-card">
                  <div className="row-between">
                    <strong style={{ fontSize: 12.5 }}>{a.measure_label_ru}</strong>
                    <span className="mono" style={{ fontSize: 11.5, fontWeight: 600 }}>
                      {fmt(a.tons)} т, {fmt(a.cost_mln_rub)} млн ₽
                    </span>
                  </div>
                  <div className="meta-line" style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
                    <span className={`badge ${a.cargo_category === 1 ? "badge-success" : "badge-warning"}`}>
                      Кат. {a.cargo_category} (411-ФЗ)
                    </span>
                    <span className="badge badge-quiet">Срок {a.lead_time_days} сут</span>
                    {hasDraftCheck && (
                      <span className="badge badge-success">
                        <Check size={11} /> {a.physical_depth_cm} ≥ {a.required_draft_cm} см
                      </span>
                    )}
                    <span className={`badge badge-${a.provenance}`}>{a.provenance}</span>
                  </div>
                  <div className="meta-line">{a.explanation_ru}</div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </>
  );
}
