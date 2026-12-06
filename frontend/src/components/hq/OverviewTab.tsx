import { useMemo } from "react";
import { ArrowRight, Bell, MapPin } from "lucide-react";
import { useOps } from "../../ops/context";
import {
  RIVERS,
  alertActiveOn,
  fmtNum,
  fmtPct,
  nodeMatchesFilter,
  nodeStateAt,
  regionIdsFor,
  riskRank,
  solverStatusRu,
  worstRisk,
  type RiskStatus,
} from "../../ops/model";
import { groupByTransport } from "../../ops/transport";
import { GlowingEffect } from "../fx/Effects";
import { RiskBadge, RiskDot } from "../geo/GeoOverlay";
import { TransportLoadIcon } from "../TransportLoadIcon";
import { AreaChart, DonutChart, Legend, SwatchLine, type XYSeries } from "./Charts";
import { Card, HqHeader, Kpi, Skeleton } from "./ui";

const MODE_COLORS = {
  river: "var(--chart-mode-river)",
  lighterage: "var(--chart-mode-lighterage)",
  winter: "var(--chart-mode-winter)",
  aviation: "var(--chart-mode-aviation)",
  unmet: "var(--risk-critical)",
};

export function OverviewTab() {
  const ops = useOps();
  const { filter, date, bundles, regions, alerts, alertStates, journal } = ops;
  const regionIds = regionIdsFor(filter);
  const list = regionIds.map((id) => bundles[id]).filter(Boolean);
  const loading = list.some((b) => b.loading && !b.forecast);

  const m = useMemo(() => {
    const catalog = list.flatMap((b) => (b.region?.nodes ?? []).filter((n) => nodeMatchesFilter(n.river, filter)).map((n) => ({ n, b })));
    const demand = catalog.reduce((a, { n }) => a + (n.demand_cat1_tons ?? 0) + (n.demand_cat2_tons ?? 0), 0);
    const factDelivered = catalog.reduce((a, { n }) => a + (n.delivered_fact_tons ?? 0), 0);
    const factCoverage = catalog.length > 0 && catalog.every(({ n }) => n.delivered_fact_tons != null);

    // Node state on the selected date
    const states = catalog.map(({ n, b }) => {
      const fn = b.forecast?.nodes.find((x) => x.node_id === n.node_id);
      const st = fn && date ? nodeStateAt(fn, b.scrubber, date) : null;
      return { n, b, status: (st?.status ?? "unknown") as RiskStatus };
    });
    const known = states.filter((s) => s.status !== "unknown");
    const atRisk = states.filter((s) => s.status === "high" || s.status === "critical");
    const tonsAtRisk = atRisk.reduce((a, s) => a + (s.n.demand_cat1_tons ?? 0) + (s.n.demand_cat2_tons ?? 0), 0);
    const popAtRisk = atRisk.reduce((a, s) => a + (s.n.population ?? 0), 0);

    // Plan of the system (LP) per node set
    const nodeIds = new Set(catalog.map(({ n }) => n.node_id));
    const actions = list.flatMap((b) => (b.plan?.actions ?? []).filter((a) => nodeIds.has(a.node_id)));
    const unmet = actions.filter((a) => (a.measure_type as string) === "UNMET_DEMAND").reduce((a, x) => a + x.tons, 0);
    const planReady = list.length > 0 && list.every((b) => b.plan);
    const planPct = planReady && demand > 0 ? (100 * (demand - unmet)) / demand : null;

    const activeAlerts = alerts.filter(
      (a) => regionIds.includes(a.regionId) && (filter === "all" || !a.river || nodeMatchesFilter(a.river, filter)) && date && alertActiveOn(a, date)
    );
    const openAlerts = activeAlerts.filter((a) => alertStates[a.id]?.status !== "resolved");
    const critical = openAlerts.filter((a) => a.severity === "critical").length;

    const savingParts = list.map((b) => b.compare?.deltas.baseline_cost_saving_mln_rub);
    const saving = savingParts.every((v) => v != null) && savingParts.length ? savingParts.reduce((a, v) => a + (v ?? 0), 0) : null;

    const fleetTotal = list.map((b) => b.region?.total_arctic_fleet_vessels);
    const fleetAffected = list.map((b) => b.region?.affected_vessels_count);
    const fleetKnown = fleetTotal.every((v) => v != null) && fleetAffected.every((v) => v != null) && list.length > 0;
    const total = fleetKnown ? fleetTotal.reduce<number>((a, v) => a + (v ?? 0), 0) : 0;
    const affected = fleetKnown ? fleetAffected.reduce<number>((a, v) => a + (v ?? 0), 0) : 0;
    const fleetPct = fleetKnown && total > 0 ? (100 * (total - affected)) / total : null;

    const decisions =
      list.reduce((a, b) => a + (b.journal?.entries.length ?? 0), 0) +
      journal.filter((j) => j.kind === "decision" && regionIds.includes(j.regionId)).length;

    // Donut: freight split of the system plan
    const by = { lighterage: 0, winter: 0, aviation: 0, river: 0 };
    for (const a of actions) {
      if (a.measure_type === "LIGHTERAGE") by.lighterage += a.tons;
      else if (a.measure_type === "WINTER_ROAD") by.winter += a.tons;
      else if (a.measure_type === "AVIATION_LAST_RESORT") by.aviation += a.tons;
    }
    by.river = Math.max(0, demand - unmet - by.lighterage - by.winter - by.aviation);

    // Area: cumulative share of the plan by lead time of the LP measures (days from the run date)
    const corrective = actions.filter((a) => (a.measure_type as string) !== "UNMET_DEMAND");
    const correctiveTons = corrective.reduce((a, x) => a + x.tons, 0);
    const base = Math.max(0, demand - unmet - correctiveTons);
    const leads = Array.from(new Set([0, ...corrective.map((a) => a.lead_time_days)])).sort((a, b) => a - b);
    const curve =
      planReady && demand > 0
        ? leads.map((d) => ({
            x: d,
            y: (100 * (base + corrective.filter((a) => a.lead_time_days <= d).reduce((s, a) => s + a.tons, 0))) / demand,
          }))
        : [];

    return {
      demand,
      factPct: factCoverage && demand > 0 ? (100 * factDelivered) / demand : null,
      known,
      atRisk,
      tonsAtRisk,
      popAtRisk,
      planPct,
      unmet,
      openAlerts,
      critical,
      saving,
      fleetPct,
      total,
      affected,
      decisions,
      by,
      curve,
      catalog,
      states,
    };
  }, [list, filter, date, alerts, alertStates, journal, regionIds]);

  if (loading) {
    return (
      <div className="hq-page">
        <HqHeader title="Обзор" />
        <div className="kpi-grid">{[0, 1, 2, 3].map((i) => <Skeleton key={i} h={110} />)}</div>
        <Skeleton h={300} />
      </div>
    );
  }

  const unknownDate = m.known.length === 0;
  const regionProv = list.map((b) => b.region?.provenance).find(Boolean) ?? null;
  const singleAsOf = list.length === 1 ? list[0].scrubber?.as_of_date ?? null : null;
  const series: XYSeries[] = [{ id: "fc", label: "Прогноз системы (HiGHS LP)", points: m.curve, variant: "area" }];

  const rivers = RIVERS.filter((r) => filter === "all" || r.key === filter).map((r) => {
    const b = bundles[r.regionId];
    const nodes = (b?.region?.nodes ?? []).filter((n) => n.river === r.river);
    const dem = nodes.reduce((a, n) => a + (n.demand_cat1_tons ?? 0) + (n.demand_cat2_tons ?? 0), 0);
    const fact = nodes.every((n) => n.delivered_fact_tons != null) ? nodes.reduce((a, n) => a + (n.delivered_fact_tons ?? 0), 0) : null;
    const ids = new Set(nodes.map((n) => n.node_id));
    const unmet = (b?.plan?.actions ?? []).filter((a) => ids.has(a.node_id) && (a.measure_type as string) === "UNMET_DEMAND").reduce((a, x) => a + x.tons, 0);
    const statuses = (b?.forecast?.nodes ?? []).filter((n) => n.river === r.river).map((n) => (date ? nodeStateAt(n, b?.scrubber, date).status : "unknown"));
    const status = statuses.length && statuses.some((s) => s !== "unknown") ? worstRisk(statuses.filter((s) => s !== "unknown")) : "unknown";
    return {
      r,
      factPct: fact != null && dem > 0 ? (100 * fact) / dem : null,
      planPct: b?.plan && dem > 0 ? (100 * (dem - unmet)) / dem : null,
      status: status as RiskStatus,
    };
  });

  const attention = [...m.openAlerts].sort((a, b) => riskRank(b.severity) - riskRank(a.severity)).slice(0, 5);

  return (
    <div className="hq-page" data-testid="tab-overview">
      <HqHeader title="Обзор" />
      {unknownDate && (
        <div className="info-note" role="status" data-testid="overview-no-data">
          <RiskDot status="unknown" /> Нет данных за выбранную дату — статусы участков не определены (не «штатно»).
        </div>
      )}

      <div className="kpi-grid">
        <GlowingEffect testId="kpi-plan-fact">
          <Kpi label="Выполнение плана" value={fmtNum(m.factPct, 1)} unit="%" prov="FACT_2026" sub={`Факт навигации 2026 · спрос ${fmtNum(m.demand / 1000, 1)} тыс. т`} />
        </GlowingEffect>
        <GlowingEffect testId="kpi-tons-risk">
          <Kpi
            label="Грузы под угрозой"
            value={unknownDate ? "н/д" : fmtNum(m.tonsAtRisk)}
            unit="т"
            prov="MODEL"
            tone={m.tonsAtRisk > 0 ? "risk" : undefined}
            sub="Спрос пунктов за участками с риском ≥ высокий"
          />
        </GlowingEffect>
        <GlowingEffect testId="kpi-critical-alerts">
          <Kpi label="Критические алерты" value={fmtNum(m.critical)} unit="шт" tone={m.critical > 0 ? "critical" : undefined} sub={`Открыто всего: ${m.openAlerts.length}`} />
        </GlowingEffect>
        <GlowingEffect testId="kpi-settlements-risk">
          <Kpi
            label="Населённые пункты под угрозой"
            value={unknownDate ? "н/д" : fmtNum(m.atRisk.length)}
            unit="шт"
            prov="ASSUMPTION"
            sub={unknownDate ? "Нет данных за дату" : `Пунктов доставки из ${m.catalog.length} · ${fmtNum(m.popAtRisk)} жит.`}
          />
        </GlowingEffect>
        <GlowingEffect testId="kpi-saving">
          <Kpi label="Ожидаемая экономия" value={fmtNum(m.saving, 1)} unit="млн ₽" prov="MODEL" sub="К статус-кво 2026, горизонт ≤14 сут" />
        </GlowingEffect>
        <GlowingEffect testId="kpi-fleet">
          <Kpi
            label="Доступность флота"
            value={fmtNum(m.fleetPct, 1)}
            unit="%"
            prov="ASSUMPTION"
            sub={m.fleetPct == null ? "Нет данных перевозчика" : `Расчётно: ${m.total - m.affected} из ${m.total} судов вне зоны мелей`}
          />
        </GlowingEffect>
        <GlowingEffect testId="kpi-plan-forecast">
          <Kpi label="Прогноз выполнения плана" value={fmtNum(m.planPct, 1)} unit="%" prov="MODEL" sub={m.unmet > 0 ? `Недовоз ${fmtNum(m.unmet)} т` : "План системы HiGHS LP, горизонт 14 сут"} />
        </GlowingEffect>
        <GlowingEffect testId="kpi-decisions">
          <Kpi label="Принятые решения" value={fmtNum(m.decisions)} unit="шт" sub="Журнал LATCH + решения диспетчера" />
        </GlowingEffect>
      </div>

      <div className="grid-2-1">
        <Card
          title="Динамика выполнения плана"
          sub="Накопленная доля спроса по срокам мер плана системы (сут от даты расчёта)"
          testId="overview-area"
          action={<Legend items={[{ label: "Прогноз системы", swatch: <SwatchLine /> }, { label: "План 100%", swatch: <SwatchLine dashed color="var(--ui-faint)" /> }, { label: "Факт 2026", swatch: <SwatchLine dashed color="var(--ui-muted)" /> }]} />}
        >
          {m.curve.length ? (
            <AreaChart
              series={series}
              yMax={100}
              xFormat={(x) => (singleAsOf ? `${x === 0 ? "Расчёт" : `Д+${Math.round(x)}`}` : `Д+${Math.round(x)}`)}
              yFormat={(y) => `${Math.round(y)}%`}
              refLines={[{ y: 100, label: "План 100%" }, ...(m.factPct != null ? [{ y: m.factPct, label: `Факт 2026 · ${fmtPct(m.factPct)}` }] : [])]}
              ariaLabel="Накопленное выполнение плана по срокам мер"
              testId="area-chart"
            />
          ) : (
            <div className="chart-empty">Нет данных плана</div>
          )}
        </Card>
        <Card title="Грузопоток по видам транспорта" sub="План системы, т" testId="overview-donut">
          <DonutChart
            testId="donut-chart"
            centerValue={`${fmtNum((m.demand - m.unmet) / 1000, 1)} тыс.`}
            centerLabel="т к доставке"
            format={(v) => `${fmtNum(v)} т`}
            segments={[
              { id: "river", label: "Речной флот", value: m.by.river, color: MODE_COLORS.river },
              { id: "lighterage", label: "Перевалка на баржи", value: m.by.lighterage, color: MODE_COLORS.lighterage },
              { id: "winter", label: "Автозимник", value: m.by.winter, color: MODE_COLORS.winter },
              { id: "aviation", label: "Авиация", value: m.by.aviation, color: MODE_COLORS.aviation },
              ...(m.unmet > 0 ? [{ id: "unmet", label: "Недовоз", value: m.unmet, color: MODE_COLORS.unmet }] : []),
            ]}
          />
        </Card>
      </div>

      <div className="grid-2">
        <Card title="Выполнение плана по рекам" sub="Факт 2026 и прогноз плана системы" testId="overview-rivers">
          <ul className="river-bars">
            {rivers.map(({ r, factPct, planPct, status }) => (
              <li key={r.key}>
                <div className="rb-head">
                  <strong>{r.label}</strong>
                  <RiskBadge status={status} />
                </div>
                <div className="rb-row">
                  <span className="rb-cap">Факт 2026</span>
                  <span className="rb-track">
                    <span className="rb-fill is-fact" style={{ width: `${Math.min(100, factPct ?? 0)}%` }} />
                  </span>
                  <span className="rb-val tnum">{fmtPct(factPct)}</span>
                </div>
                <div className="rb-row">
                  <span className="rb-cap">План системы</span>
                  <span className="rb-track">
                    <span className="rb-fill is-plan" style={{ width: `${Math.min(100, planPct ?? 0)}%` }} />
                  </span>
                  <span className="rb-val tnum">{fmtPct(planPct)}</span>
                </div>
              </li>
            ))}
          </ul>
        </Card>
        <Card
          title="Требуют внимания"
          testId="overview-attention"
          action={
            <button type="button" className="ui-btn ui-btn-sm" onClick={() => ops.setTab("alerts")}>
              <Bell size={13} aria-hidden="true" /> Центр алертов
            </button>
          }
        >
          {attention.length === 0 ? (
            <p className="muted">{unknownDate ? "Нет данных за выбранную дату." : "Открытых алертов на выбранную дату нет."}</p>
          ) : (
            <ul className="attn-list">
              {attention.map((a) => (
                <li key={a.id}>
                  <RiskDot status={a.severity} />
                  <div className="attn-body">
                    <strong>{a.title}</strong>
                    <span className="muted">{a.source}</span>
                  </div>
                  <div className="attn-actions">
                    <button
                      type="button"
                      className="ui-icon-btn"
                      title="Показать на карте"
                      aria-label="Показать на карте"
                      disabled={a.lon == null}
                      onClick={() => ops.showOnMap(a)}
                    >
                      <MapPin size={15} />
                    </button>
                    <button
                      type="button"
                      className="ui-icon-btn"
                      title="Открыть в Центре алертов"
                      aria-label="Открыть в Центре алертов"
                      onClick={() => {
                        ops.setFocusAlertId(a.id);
                        ops.setTab("alerts");
                      }}
                    >
                      <ArrowRight size={15} />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Card
        title="Последние рекомендации оптимизатора"
        sub="«До» — статус-кво 2026, «После» — план системы (≤14 сут); заливка силуэта = средняя загрузка рейса"
        testId="overview-recos"
        action={
          <button type="button" className="ui-btn ui-btn-sm" onClick={() => ops.setTab("optimization")}>
            Оптимизация <ArrowRight size={13} aria-hidden="true" />
          </button>
        }
      >
        <div className="reco-grid">
          {list.map((b) => {
            const region = regions.find((r) => r.region_id === b.regionId);
            const nodeIds = new Set((region?.nodes ?? []).filter((n) => nodeMatchesFilter(n.river, filter)).map((n) => n.node_id));
            const grouped = groupByTransport((b.plan?.actions ?? []).filter((a) => nodeIds.has(a.node_id)), region);
            const sq = b.compare?.status_quo_2026;
            const was = b.compare?.as_was_2026;
            const s = b.compare?.baseline_scenario?.summary ?? b.plan?.summary;
            return (
              <div key={b.regionId} className="reco" data-testid={`overview-reco-${b.regionId}`}>
                <div className="reco-head">
                  <strong>{region?.short_name ?? b.regionId}</strong>
                  {b.plan?.solver_status && <span className="muted">HiGHS LP · {solverStatusRu(b.plan.solver_status)}</span>}
                </div>
                <div className="reco-ba">
                  <div className="reco-col">
                    <span className="reco-cap">До · статус-кво 2026</span>
                    <dl>
                      <dt>Затраты</dt>
                      <dd className="tnum">{fmtNum(sq?.total_cost_mln_rub ?? was?.estimated_total_cost_mln_rub, 1)} млн ₽</dd>
                      <dt>Авиарейсы</dt>
                      <dd className="tnum">{fmtNum(sq?.aviation_flights ?? was?.emergency_aviation_flights)}</dd>
                      <dt>Простои</dt>
                      <dd className="tnum">
                        {sq?.idle_vessel_days != null ? `${fmtNum(sq.idle_vessel_days, 1)} судо-сут` : `${fmtNum(was?.shortfall_tons)} т`}
                      </dd>
                    </dl>
                  </div>
                  <div className="reco-col">
                    <span className="reco-cap">После · план системы</span>
                    <dl>
                      <dt>Затраты</dt>
                      <dd className="tnum">{fmtNum(s?.total_cost_mln_rub, 1)} млн ₽</dd>
                      <dt>Авиарейсы</dt>
                      <dd className="tnum">{fmtNum(s?.aviation_flights_count)}</dd>
                      <dt>Недовоз</dt>
                      <dd className="tnum">{fmtNum(s?.unmet_tons ?? 0)} т</dd>
                    </dl>
                  </div>
                </div>
                <div className="reco-icons">
                  {grouped.groups.map((g) => (
                    <TransportLoadIcon key={g.key} compact kind={g.kind} tons={g.tons} capacityTons={g.capacityTons} voyages={g.voyages} />
                  ))}
                </div>
                <span className="muted small">Источник: {regionProv ? "План оптимизатора HiGHS LP и ретроспектива 2026" : "н/д"}</span>
              </div>
            );
          })}
        </div>
      </Card>
    </div>
  );
}
