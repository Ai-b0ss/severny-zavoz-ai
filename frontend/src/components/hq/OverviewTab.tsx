import { useMemo } from "react";
import type { RerouteAction } from "../../api/client";
import { Bell, MapPin } from "lucide-react";
import { useOps } from "../../ops/context";
import {
  RIVERS,
  fmtDate,
  openAlertsOn,
  fmtNum,
  fmtPct,
  nodeMatchesFilter,
  nodeStateAt,
  regionIdsFor,
  riskRank,
  worstRisk,
  type RiskStatus,
} from "../../ops/model";
import { groupByTransport } from "../../ops/transport";
import { GlowingEffect } from "../fx/Effects";
import { RiskBadge, RiskDot } from "../geo/GeoOverlay";
import { TransportLoadIcon } from "../TransportLoadIcon";

import { AreaChart, DonutChart, type XYSeries } from "./Charts";
import { Card, HqHeader, Kpi, Skeleton } from "./ui";

const MODE_COLORS = {
  river: "#3B82F6",
  lighterage: "#06B6D4",
  winter: "#F59E0B",
  aviation: "#EF4444",

};

/** Russian plural: plural(5, ["авиарейс", "авиарейса", "авиарейсов"]). */
function plural(n: number, forms: [string, string, string]): string {
  const a = Math.abs(Math.round(n)) % 100;
  const b = a % 10;
  if (a > 10 && a < 20) return forms[2];
  if (b === 1) return forms[0];
  if (b >= 2 && b <= 4) return forms[1];
  return forms[2];
}

const signed = (v: number, digits = 0) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${fmtNum(Math.abs(v), digits)}`;

// Deferred freight and unmet demand are not shipments.
function shipment(a: RerouteAction) {
  return a.measure_type !== "UNMET_DEMAND" && a.measure_type !== "DEFERRED";
}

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
    const factCoverage = list.length === regionIds.length && catalog.length > 0 && catalog.every(({ n }) => n.delivered_fact_tons != null);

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

    // Plan of the system (HiGHS LP) per node set
    const nodeIds = new Set(catalog.map(({ n }) => n.node_id));
    const actions = list.flatMap((b) => (b.compare?.baseline_scenario.actions ?? []).filter((a) => nodeIds.has(a.node_id)));
    const shipments = actions.filter(shipment);
    const planned = shipments.reduce((sum, a) => sum + a.tons, 0);
    const planReady = list.length === regionIds.length && list.every((b) => b.compare) && actions.length > 0;
    const planPct = planReady && demand > 0 ? Math.min(100, 100 * planned / demand) : null;

    const openAlerts = openAlertsOn(alerts, alertStates, filter, date);
    const critical = openAlerts.filter((a) => a.severity === "critical").length;

    const savingParts = list.map((b) => b.compare?.deltas.baseline_cost_saving_mln_rub);
    const saving = list.length === regionIds.length && savingParts.every((v) => v != null) && savingParts.length ? savingParts.reduce((a, v) => a + (v ?? 0), 0) : null;

    const fleetTotal = list.map((b) => b.region?.total_arctic_fleet_vessels);
    const fleetAffected = list.map((b) => b.region?.affected_vessels_count);
    const fleetKnown = list.length === regionIds.length && fleetTotal.every((v) => v != null) && fleetAffected.every((v) => v != null) && list.length > 0;
    const total = fleetKnown ? fleetTotal.reduce<number>((a, v) => a + (v ?? 0), 0) : 0;
    const affected = fleetKnown ? fleetAffected.reduce<number>((a, v) => a + (v ?? 0), 0) : 0;
    const fleetPct = fleetKnown && total > 0 ? (100 * (total - affected)) / total : null;

    const decisions =
      list.reduce((a, b) => a + (b.journal?.entries.length ?? 0), 0) +
      journal.filter((j) => j.kind === "decision" && regionIds.includes(j.regionId)).length;

    // Donut: freight split of the system plan
    const by = { lighterage: 0, winter: 0, aviation: 0, river: 0 };
    for (const a of shipments) {
      if (a.measure_type === "LIGHTERAGE") by.lighterage += a.tons;
      else if (a.measure_type === "WINTER_ROAD") by.winter += a.tons;
      else if (a.measure_type === "AVIATION_LAST_RESORT") by.aviation += a.tons;
      else by.river += a.tons;
    }

    // Accumulate scheduled shipments only. A missing action is not a day-zero delivery.
    const daily = new Map<number, number>();
    for (const a of shipments) {
      daily.set(a.lead_time_days, (daily.get(a.lead_time_days) ?? 0) + a.tons);
    }
    const lastLead = Math.max(1, ...daily.keys());
    let cumulative = 0;
    const curve = planReady && demand > 0
      ? Array.from({ length: lastLead + 1 }, (_, x) => {
          cumulative += daily.get(x) ?? 0;
          return { x, y: Math.min(100, 100 * cumulative / demand) };
        })
      : [];

    // The HQ server snapshot on the date takes precedence over the client-side estimate
    const snap = ops.server.ready ? ops.server.snapshot?.kpis ?? null : null;
    const serverTonsAtRisk = snap?.cargo_at_risk_tons ?? null;
    const serverSettlements = snap?.settlements_at_risk_count ?? null;
    const serverDecisions = snap?.accepted_decisions_count ?? null;

    return {
      demand,
      planReady,
      factDelivered: factCoverage ? factDelivered : null,
      serverTonsAtRisk,
      serverSettlements,
      serverDecisions,
      factPct: factCoverage && demand > 0 ? (100 * factDelivered) / demand : null,
      known,
      atRisk,
      tonsAtRisk,
      popAtRisk,
      planPct,
      planned,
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
  }, [list, filter, date, alerts, alertStates, journal, regionIds, ops.server.ready, ops.server.snapshot]);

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
  const lastDay = m.curve.length ? m.curve[m.curve.length - 1].x : 0;
  const series: XYSeries[] = [
    { id: "plan", label: "План системы", points: m.curve, variant: "area", color: "var(--viz-plan)" },
  ];
  const xTicks = Array.from(new Set([0, Math.round(lastDay / 3), Math.round(lastDay * 2 / 3), lastDay]));
  const dayLabel = (x: number) => String(Math.round(x));
  const dayTip = (x: number) => `День ${Math.round(x)} плана`;

  const rivers = RIVERS.filter((r) => filter === "all" || r.key === filter).map((r) => {
    const b = bundles[r.regionId];
    const nodes = (b?.region?.nodes ?? []).filter((n) => n.river === r.river);
    const dem = nodes.reduce((a, n) => a + (n.demand_cat1_tons ?? 0) + (n.demand_cat2_tons ?? 0), 0);
    const fact = nodes.every((n) => n.delivered_fact_tons != null) ? nodes.reduce((a, n) => a + (n.delivered_fact_tons ?? 0), 0) : null;
    const ids = new Set(nodes.map((n) => n.node_id));
    const actions = (b?.compare?.baseline_scenario.actions ?? []).filter((a) => ids.has(a.node_id));
    const planned = actions.filter(shipment).reduce((a, x) => a + x.tons, 0);
    const statuses = (b?.forecast?.nodes ?? []).filter((n) => n.river === r.river).map((n) => (date ? nodeStateAt(n, b?.scrubber, date).status : "unknown"));
    const status = statuses.length && statuses.some((s) => s !== "unknown") ? worstRisk(statuses.filter((s) => s !== "unknown")) : "unknown";
    return {
      r,
      factPct: fact != null && dem > 0 ? (100 * fact) / dem : null,
      planPct: actions.length && dem > 0 ? Math.min(100, 100 * planned / dem) : null,
      status: status as RiskStatus,
    };
  });

  const attention = [...m.openAlerts].sort((a, b) => riskRank(b.severity) - riskRank(a.severity)).slice(0, 5);
  const basinName = list.length === 1 ? list[0].region?.short_name ?? null : null;

  return (
    <div className="hq-page" data-testid="tab-overview">
      <HqHeader title="Обзор" />
      {unknownDate && (
        <div className="info-note" role="status" data-testid="overview-no-data">
          <RiskDot status="unknown" /> Нет данных за выбранную дату — статусы участков не определены (не «штатно»).
        </div>
      )}

      <section className="summary-section" aria-label="Обстановка на дату">
        <h2>Риски на {fmtDate(date)}</h2>
        <div className="summary-risks" data-testid="overview-status">
          <button type="button" className="risk-summary-link" data-testid="kpi-critical-alerts" onClick={() => ops.setTab("alerts")}>
            <span>Открытые угрозы</span>
            <strong className="tnum">{unknownDate && !m.openAlerts.length ? "н/д" : m.openAlerts.length}</strong>
            <span className={m.critical ? "critical-count" : ""}>{m.critical ? `Критических: ${m.critical}` : "Открыть"} →</span>
          </button>
          {!m.openAlerts.length && m.atRisk.length > 0 && (
            <p className="risk-explanation">На дату есть участки с высоким риском по глубине. Открытых уведомлений за этот период нет.</p>
          )}
          <div data-testid="status-tons-risk">
            <span>Груз под угрозой</span>
            <strong className="tnum">{unknownDate ? "н/д" : `${fmtNum(m.serverTonsAtRisk ?? m.tonsAtRisk)} т`}</strong>
            <span>Спрос в пунктах риска</span>
          </div>
          <div data-testid="status-settlements-risk">
            <span>Пункты под угрозой</span>
            <strong className="tnum">{unknownDate ? "н/д" : `${fmtNum(m.serverSettlements ?? m.atRisk.length)} из ${m.catalog.length}`}</strong>
            <span>{!unknownDate && m.popAtRisk > 0 && m.atRisk.length === (m.serverSettlements ?? m.atRisk.length) ? `${fmtNum(m.popAtRisk)} жителей` : "Высокий и критический риск"}</span>
          </div>
        </div>
      </section>

      <section className="summary-section" aria-label="Сезонный спрос">
        <h2>Покрытие спроса за сезон 2026</h2>
        <div className="kpi-grid kpi-grid-main summary-pair">
          <GlowingEffect testId="kpi-plan-fact">
            <Kpi label="Факт · рекой" value={fmtNum(m.factPct, 1)} unit="%"
              sub={m.factDelivered == null ? "Нет данных о доставке" : `${fmtNum(m.factDelivered)} из ${fmtNum(m.demand)} т`} />
          </GlowingEffect>
          <GlowingEffect testId="status-plan-forecast">
            <Kpi label="План · все виды" value={fmtNum(m.planPct, 1)} unit="%"
              sub={m.planReady ? `${fmtNum(m.planned)} из ${fmtNum(m.demand)} т` : "Нет сезонного плана"} />
          </GlowingEffect>
        </div>
        {m.planReady && m.demand > 0 && (
          <p className="season-split">
            План по воде с учётом барж — <b className="tnum">{fmtNum(m.by.river + m.by.lighterage)} т</b>
            {m.by.winter > 0 && <> · по зимнику — <b className="tnum">{fmtNum(m.by.winter)} т</b></>}
            {m.by.aviation > 0 && <> · авиацией — <b className="tnum">{fmtNum(m.by.aviation)} т</b></>}
          </p>
        )}
      </section>

      <div className="grid-2-1">
        <Card
          title="Выполнение сезонного плана"
          sub="Доля спроса по плану, % · дни с начала расчёта"
          testId="overview-area"
        >
          {m.curve.length ? (
            <AreaChart
              series={series}
              yMax={100}
              xFormat={dayLabel}
              xTipFormat={dayTip}
              xTickValues={xTicks}
              yFormat={(y) => `${fmtNum(y, y % 1 === 0 ? 0 : 1)}%`}
              refLines={[{ y: 100, label: "100% плана" }]}
              ariaLabel="Накопленное выполнение плана по дням"
              testId="area-chart"
            />
          ) : (
            <div className="chart-empty">Нет данных плана</div>
          )}
        </Card>
        <Card title="Грузопоток по видам транспорта" sub="План системы, т" testId="overview-donut">
          {m.planReady ? <DonutChart
            testId="donut-chart"
            centerValue={`${fmtNum(m.planned / 1000, 1)} тыс.`}
            centerLabel="т к доставке"
            format={(v) => `${fmtNum(v)} т`}
            segments={[
              { id: "river", label: "Речной флот", value: m.by.river, color: MODE_COLORS.river },
              { id: "lighterage", label: "Перевалка на баржи", value: m.by.lighterage, color: MODE_COLORS.lighterage },
              { id: "winter", label: "Автозимник", value: m.by.winter, color: MODE_COLORS.winter },
              { id: "aviation", label: "Авиация", value: m.by.aviation, color: MODE_COLORS.aviation },
            ]}
          /> : <div className="chart-empty">Нет данных плана</div>}
        </Card>
      </div>

      <div className="grid-2">
        <Card title="Покрытие спроса по рекам" testId="overview-rivers">
          <ul className="river-bars">
            {rivers.map(({ r, factPct, planPct, status }) => (
              <li key={r.key}>
                <div className="rb-head">
                  <strong>{r.label}</strong>
                  <RiskBadge status={status} />
                </div>
                <div className="rb-row">
                  <span className="rb-cap">Факт рекой</span>
                  <span className="rb-track">
                    <span className="rb-fill is-fact" style={{ width: `${Math.min(100, factPct ?? 0)}%` }} />
                  </span>
                  <span className="rb-val tnum">{fmtPct(factPct)}</span>
                </div>
                <div className="rb-row">
                  <span className="rb-cap">План всего</span>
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
              <Bell size={13} aria-hidden="true" /> Центр угроз
            </button>
          }
        >
          {attention.length === 0 ? (
            <p className="muted">{unknownDate ? "Нет данных за выбранную дату." : "Открытых угроз на выбранную дату нет."}</p>
          ) : (
            <ul className="attn-list">
              {attention.map((a) => (
                <li key={a.id}>
                  <RiskDot status={a.severity} />
                  <div className="attn-body">
                    <strong>{a.title}</strong>
                    {(a.river || a.nodeName) && <span className="muted">{[a.river, a.nodeName].filter(Boolean).join(" · ")}</span>}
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
                      className="ui-btn ui-btn-sm"
                      title="Открыть в Центре угроз"
                      onClick={() => {
                        ops.setFocusAlertId(a.id);
                        ops.setTab("alerts");
                      }}
                    >
                      Открыть
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <section className="summary-section" aria-label="Показатели бассейна">
        <h2>{basinName ?? "Все бассейны"} · сезон 2026</h2>
        <div className="kpi-grid kpi-grid-main summary-pair">
          <GlowingEffect testId="kpi-saving">
            <Kpi label="Расчётная экономия" value={m.saving == null ? "н/д" : signed(m.saving, 1)} unit="млн ₽"
              tone={m.saving != null && m.saving > 0 ? "good" : undefined} sub="Относительно сценария без прогноза" />
          </GlowingEffect>
          <GlowingEffect testId="kpi-fleet">
            <Kpi label="Доступность флота" value={fmtNum(m.fleetPct, 1)} unit="%"
              sub={m.fleetPct == null ? "Нет данных перевозчика" : `${m.total - m.affected} из ${m.total} судов вне мелей`} />
          </GlowingEffect>
        </div>
        <button type="button" className="status-item status-link" onClick={() => ops.setTab("journal")} data-testid="status-decisions">
          Принятые решения <b className="tnum">{fmtNum(m.serverDecisions ?? m.decisions)}</b> →
        </button>
      </section>
      <Card
        title="Сравнение сценариев по бассейнам"
        sub="Сезон 2026 · без прогноза и с прогнозом глубины"
        testId="overview-recos"
        action={
          <button type="button" className="ui-btn ui-btn-sm" onClick={() => ops.setTab("optimization")}>
            Оптимизация
          </button>
        }
      >
        <div className={`reco-grid ${list.length > 1 ? "is-multi" : ""}`}>
          {list.map((b) => {
            const region = regions.find((r) => r.region_id === b.regionId);
            const nodeIds = new Set((region?.nodes ?? []).filter((n) => nodeMatchesFilter(n.river, filter)).map((n) => n.node_id));
            const grouped = groupByTransport((b.compare?.baseline_scenario.actions ?? []).filter((a) => nodeIds.has(a.node_id)), region);
            const sq = b.compare?.status_quo_2026;

            const s = b.compare?.baseline_scenario?.summary;
            const fm = b.compare?.baseline_scenario?.fleet_metrics;
            const afterIdle =
              sq?.idle_vessel_days != null && fm?.saved_vessel_days != null
                ? Math.max(0, sq.idle_vessel_days - fm.saved_vessel_days)
                : null;
            const rows: Array<{ id: string; label: string; before: number | null; after: number | null; unit: string; digits: number; delta: (d: number, after: number) => string }> = [
              {
                id: "cost",
                label: "Затраты",
                before: sq?.total_cost_mln_rub ?? null,
                after: s?.total_cost_mln_rub ?? null,
                unit: "млн ₽",
                digits: 1,
                delta: (d) => `${signed(d, 1)} млн ₽`,
              },
              {
                id: "avia",
                label: "Авиарейсы",
                before: sq?.aviation_flights ?? null,
                after: s?.aviation_flights_count ?? null,
                unit: "",
                digits: 0,
                delta: (d) => `${signed(d)} ${plural(d, ["авиарейс", "авиарейса", "авиарейсов"])}`,
              },
              sq?.idle_vessel_days != null
                ? {
                    id: "idle",
                    label: "Простои",
                    before: sq.idle_vessel_days,
                    after: afterIdle,
                    unit: "судо-сут",
                    digits: 1,
                    delta: (d) => `${signed(d, 1)} судо-сут`,
                  }
                : {
                    id: "unmet",
                    label: "Недовоз",
                    before: sq?.unmet_tons ?? null,
                    after: s?.unmet_tons ?? null,
                    unit: "т",
                    digits: 0,
                    delta: (d, after) => (after === 0 ? "0 т недовоза" : `${signed(d)} т`),
                  },
            ];
            return (
              <div key={b.regionId} className="reco" data-testid={`overview-reco-${b.regionId}`}>
                <div className="reco-head">
                  <strong>{region?.short_name ?? b.regionId}</strong>
                </div>
                <table className="reco-table">
                  <thead>
                    <tr>
                      <th scope="col">
                        <span className="sr-only">Показатель</span>
                      </th>
                      <th scope="col">До · статус-кво 2026</th>
                      <th scope="col">После · план системы</th>
                      <th scope="col">Изменение</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => {
                      const d = r.before != null && r.after != null ? r.after - r.before : null;
                      return (
                        <tr key={r.id}>
                          <th scope="row">{r.label}</th>
                          <td className="tnum">
                            {fmtNum(r.before, r.digits)}
                            {r.unit && r.before != null ? ` ${r.unit}` : ""}
                          </td>
                          <td className="tnum">
                            {fmtNum(r.after, r.digits)}
                            {r.unit && r.after != null ? ` ${r.unit}` : ""}
                          </td>
                          <td
                            className={`tnum reco-delta ${d == null ? "" : d < 0 || (r.id === "unmet" && r.after === 0) ? "is-good" : d > 0 && r.id !== "cost" ? "is-bad" : ""}`}
                          >
                            {d == null ? "н/д" : r.delta(d, r.after ?? 0)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                {grouped.groups.length > 0 && (
                  <figure className="reco-fleet">
                    <figcaption>Загрузка по сезонному плану · выбранные реки</figcaption>
                    <div className="reco-icons">
                      {grouped.groups.map((g) => (
                        <TransportLoadIcon key={g.key} compact kind={g.kind} tons={g.tons} capacityTons={g.capacityTons} voyages={g.voyages} />
                      ))}
                    </div>
                  </figure>
                )}
              </div>
            );
          })}
        </div>
      </Card>
    </div>
  );
}
