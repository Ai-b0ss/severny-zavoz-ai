import { useState } from "react";
import {
  AlertTriangle,
  Anchor,
  CheckCircle2,
  Clock,
  RefreshCw,
  ShieldCheck,
  Snowflake,
  SlidersHorizontal,
} from "lucide-react";
import {
  type CounterfactualResponse,
  fmt,
  type ReroutePlan,
  type RerouteRequest,
} from "../api/client";

interface ReroutePanelProps {
  request: RerouteRequest;
  onChangeRequest: (next: RerouteRequest) => void;
  plan: ReroutePlan;
  counterfactuals: CounterfactualResponse | null;
  isFetching: boolean;
  onRefresh: () => void;
}

const LEVER_ICONS: Record<string, typeof Anchor> = {
  no_lighterage: Anchor,
  no_expedite: Clock,
  no_winter_deferral: Snowflake,
  no_storm: AlertTriangle,
};

const LEVER_SHORT: Record<string, string> = {
  no_lighterage: "Лихтеровка (паузка)",
  no_expedite: "Раннее предупреждение",
  no_winter_deferral: "Перенос на автозимник",
  no_storm: "Цена шторма и просадки",
};

export function ReroutePanel({
  request,
  onChangeRequest,
  plan,
  counterfactuals,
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
          <div>
            <h3 className="card-title">
              <SlidersHorizontal size={15} /> Параметры навигации и рычаги
            </h3>
            <div className="card-sub">Детерминированный пересчёт с жёсткой физикой осадки и 411-ФЗ</div>
          </div>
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
          <div className="kpi-label">Лихтеровка · Авиамост</div>
          <div className="kpi-value">
            {fmt(s.lighterage_tons)} т · {s.aviation_flights_count} р.
          </div>
          <div className="kpi-sub">
            Авиа: {fmt(s.aviation_tons)} т · Зимник: {fmt(s.winter_road_tons)} т
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Демередж ({fm?.carrier_name ?? "флот"})</div>
          <div className="kpi-value ok">+{fm ? fmt(fm.demurrage_saving_mln_rub) : "0"} млн ₽</div>
          <div className="kpi-sub">
            {fm ? `${fmt(fm.saved_vessel_days)} судо-сут · загрузка ${fm.fleet_load_factor_pct}%` : "Показатели флота"}
          </div>
        </div>
      </div>

      {/* Signature Deep-Navy Counterfactual Showcase */}
      {counterfactuals && (
        <div className="inverse-deck">
          <h3>Контрфактический вклад каждого рычага</h3>
          <p>Сколько млн ₽ и рейсов Ан-26 / Ми-8 экономит каждая управленческая мера при текущих параметрах.</p>
          <div className="cf-cards">
            {counterfactuals.levers.map((lv) => {
              const Icon = LEVER_ICONS[lv.id] ?? Anchor;
              const isStorm = lv.id === "no_storm";
              const sign = isStorm ? "+" : lv.cost_saving_mln_rub >= 0 ? "+" : "";
              return (
                <div key={lv.id} className="cf-card">
                  <div className="cf-head">
                    <span className={`cf-icon ${isStorm ? "storm" : ""}`}>
                      <Icon size={13} />
                    </span>
                    <span className={`cf-val ${isStorm ? "storm" : ""}`}>
                      {sign}{fmt(isStorm ? Math.max(0, lv.cost_saving_mln_rub) : lv.cost_saving_mln_rub)} млн ₽
                    </span>
                  </div>
                  <div className="cf-label">{LEVER_SHORT[lv.id] ?? lv.title_ru}</div>
                  <div className="cf-detail">
                    {isStorm
                      ? `Доп. рейсов: +${lv.avia_flights_saved} (${fmt(lv.avia_tons_saved)} т)`
                      : `Спасено рейсов: ${lv.avia_flights_saved} (${fmt(lv.avia_tons_saved)} т)`}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Custom Animated Bar Comparison (GoatWhistle casechamp/gleam BarChart pattern) */}
      {counterfactuals && (
        <div className="card">
          <h3 className="card-title">Декомпозиция экономического эффекта</h3>
          <div className="bar-list">
            {counterfactuals.levers.map((lv) => {
              const isStorm = lv.id === "no_storm";
              const pct = Math.min(100, Math.max(4, (Math.abs(lv.cost_saving_mln_rub) / maxAbsImpact) * 100));
              return (
                <div key={lv.id} className="bar-row">
                  <div className="bar-row-meta">
                    <span>{LEVER_SHORT[lv.id] ?? lv.title_ru}</span>
                    <strong className="mono">
                      {isStorm ? "+" : ""}{fmt(lv.cost_saving_mln_rub)} млн ₽
                    </strong>
                  </div>
                  <div className="bar-track">
                    <div className={`bar-fill ${isStorm ? "storm" : ""}`} style={{ width: `${pct}%` }} />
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
          <div>
            <h3 className="card-title">
              <ShieldCheck size={15} /> Журнал решений (411-ФЗ)
            </h3>
            <div className="card-sub">Каждая мера верифицирована по осадке и категории груза</div>
          </div>
        </div>

        <div className="segmented" style={{ marginBottom: 10, width: "100%", justifyContent: "space-between" }}>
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
          filteredActions.map((a, idx) => {
            const hasDraftCheck = (a.required_draft_cm ?? 0) > 0 && (a.physical_depth_cm ?? 0) > 0;
            return (
              <div key={`${a.node_id}-${a.measure_type}-${idx}`} className={`action-card ${a.measure_type}`}>
                <div className="row-between">
                  <strong style={{ fontSize: 12.5 }}>{a.measure_label_ru}</strong>
                  <span className="mono" style={{ fontSize: 11.5, fontWeight: 700 }}>
                    {fmt(a.tons)} т · {fmt(a.cost_mln_rub)} млн ₽
                  </span>
                </div>
                <div className="meta-line" style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <span className={`badge ${a.cargo_category === 1 ? "badge-FACT_2026" : "badge-ASSUMPTION"}`}>
                    Кат. {a.cargo_category} (411-ФЗ)
                  </span>
                  <span className="badge badge-MODEL">Срок {a.lead_time_days} сут</span>
                  {hasDraftCheck && (
                    <span className="badge badge-success">
                      <CheckCircle2 size={10} /> {a.physical_depth_cm} ≥ {a.required_draft_cm} см
                    </span>
                  )}
                </div>
                <div className="meta-line">{a.explanation_ru}</div>
              </div>
            );
          })
        )}
      </div>
    </>
  );
}
