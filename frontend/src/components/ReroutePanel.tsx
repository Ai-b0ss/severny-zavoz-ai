import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  Copy,
  Download,
  Edit3,
  GitBranch,
  Lock,
  MapPin,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  X,
} from "lucide-react";
import {
  api,
  type CounterfactualResponse,
  fmt,
  fmtInt,
  fmtSigned,
  fmtWaterDrop,
  type HitlQuoteResponse,
  type ParetoPortfolioResponse,
  type ParetoStrategy,
  type ProvenanceResponse,
  type RegionForecast,
  type ReroutePlan,
  type RerouteRequest,
  scenarioLabelForRegion,
  SEASON_LABEL_RU,
  type SeasonFilter,
  type Slo411Status,
} from "../api/client";
import {
  DISPOSITION_LABEL_RU,
  type DispositionStatus,
  LATCH_REASON_LABEL_MAP,
  LATCH_REASON_OPTIONS,
  makeActionDispositionKeys,
  makeSolverActionKey,
  summarizeDispositions,
  useDispositions,
  useLatchJournal,
} from "../utils/dispositions";
import type { MapFlowSnapshot } from "./ArcticMap";
import { DecisionProofPanel } from "./DecisionProofPanel";
import { humanizePlanText } from "../ops/labels";

interface ReroutePanelProps {
  request: RerouteRequest;
  onChangeRequest: (next: RerouteRequest) => void;
  plan: ReroutePlan;
  counterfactuals: CounterfactualResponse | null;
  seasonFilter: SeasonFilter;
  sentinelAvailable?: boolean;
  isFetching: boolean;
  provenance?: ProvenanceResponse | null;
  forecast?: RegionForecast | null;
  onApplyFlowOverride?: (flow: MapFlowSnapshot) => void;
  onResetFlowOverride?: () => void;
  onRefresh: () => void;
}

function sloBadgeClass(status: Slo411Status): string {
  if (status === "PASS") return "badge-success";
  if (status === "WARN") return "badge-warning";
  return "badge-danger";
}

function planToFlowSnapshot(
  p: ReroutePlan,
  source: "latch" | "pareto",
  labelRu: string
): MapFlowSnapshot {
  const s = p.summary;
  const standardRiver = Math.max(
    0,
    s.delivered_tons - s.lighterage_tons - s.winter_road_tons - s.aviation_tons - (s.deferred_tons ?? 0)
  );
  return {
    source,
    regionId: p.region_id,
    labelRu,
    isLiveOverride: true,
    riverTons: standardRiver,
    lighterageTons: s.lighterage_tons,
    winterRoadTons: s.winter_road_tons,
    aviationTons: s.aviation_tons,
    aviationFlights: s.aviation_flights_count,
    deficitTons: s.unmet_tons ?? 0,
  };
}

function getParetoCostMln(st: ParetoStrategy): number {
  return st.summary?.total_cost_mln_rub ?? st.total_cost_mln_rub ?? 0;
}

function getParetoAviaFlights(st: ParetoStrategy): number {
  return st.summary?.aviation_flights_count ?? st.aviation_flights ?? 0;
}

function getParetoCat1PreFreezePct(st: ParetoStrategy): number {
  return (
    st.summary?.cat1_timely_pre_freeze_pct ??
    st.cat1_timely_pre_freeze_pct ??
    st.summary?.cat1_completion_pct ??
    st.cat1_completion_pct ??
    0
  );
}

function paretoStrategyToFlowSnapshot(
  regionId: string,
  st: ParetoStrategy,
  fallbackPlan: ReroutePlan
): MapFlowSnapshot {
  if (st.plan) {
    return planToFlowSnapshot(st.plan, "pareto", `Парето: ${st.label_ru}`);
  }
  const s = st.summary;
  if (s) {
    const standardRiver = Math.max(
      0,
      s.delivered_tons - s.lighterage_tons - s.winter_road_tons - s.aviation_tons - (s.deferred_tons ?? 0)
    );
    return {
      source: "pareto",
      regionId,
      labelRu: `Парето: ${st.label_ru}`,
      isLiveOverride: true,
      riverTons: standardRiver,
      lighterageTons: s.lighterage_tons,
      winterRoadTons: s.winter_road_tons,
      aviationTons: s.aviation_tons,
      aviationFlights: s.aviation_flights_count,
      deficitTons: s.unmet_tons ?? 0,
    };
  }
  const totalTons = fallbackPlan.summary.total_planned_tons;
  const lgt = st.lighterage_tons ?? fallbackPlan.summary.lighterage_tons;
  const win = st.winter_road_tons ?? fallbackPlan.summary.winter_road_tons;
  const flights = getParetoAviaFlights(st);
  const avia = st.aviation_tons ?? flights * 4;
  const river =
    st.river_tons != null
      ? Math.max(0, st.river_tons - lgt)
      : Math.max(0, totalTons - lgt - win - avia - (st.unmet_tons ?? 0));
  return {
    source: "pareto",
    regionId,
    labelRu: `Парето: ${st.label_ru}`,
    isLiveOverride: true,
    riverTons: river,
    lighterageTons: lgt,
    winterRoadTons: win,
    aviationTons: avia,
    aviationFlights: flights,
    deficitTons: st.unmet_tons ?? 0,
  };
}

const LEVER_SHORT: Record<string, string> = {
  no_lighterage: "Лихтеровка (паузка)",
  no_expedite: "Раннее предупреждение",
  no_winter_deferral: "Перенос на автозимник",
  no_partial_load: "Недогруз",
};

function totalTons(value: Record<string, number> | number | null | undefined): string {
  if (value == null) return "—";
  return fmt(
    typeof value === "number"
      ? value
      : Object.values(value).reduce((total, tons) => total + tons, 0)
  );
}

export function ReroutePanel({
  request,
  onChangeRequest,
  plan,
  counterfactuals,
  seasonFilter,
  sentinelAvailable,
  isFetching,
  provenance = null,
  forecast = null,
  onApplyFlowOverride,
  onResetFlowOverride,
  onRefresh,
}: ReroutePanelProps) {
  const [filter, setFilter] = useState<string>("ALL");
  const { dispositions, setStatus } = useDispositions();
  const { entries: latchJournalEntries, addEntry: addLatchEntry } = useLatchJournal(plan.region_id);

  // LATCH HITL live quote / commit state
  const [modifiedCaps, setModifiedCaps] = useState<Record<string, number>>({});
  const [hitlQuote, setHitlQuote] = useState<HitlQuoteResponse | null>(null);
  const [quoteLoading, setQuoteLoading] = useState<boolean>(false);
  const [quoteError, setQuoteError] = useState<string | null>(null);
  const [commitLoading, setCommitLoading] = useState<boolean>(false);
  const [commitError, setCommitError] = useState<string | null>(null);
  const [committedQuoteId, setCommittedQuoteId] = useState<string | null>(null);
  const [redReasonCode, setRedReasonCode] = useState<string>("");
  const [redReasonText, setRedReasonText] = useState<string>("");
  const [copiedSha, setCopiedSha] = useState<boolean>(false);

  // QD-Rec Pareto portfolio opt-in state
  const [paretoData, setParetoData] = useState<ParetoPortfolioResponse | null>(null);
  const [paretoLoading, setParetoLoading] = useState<boolean>(false);
  const [paretoError, setParetoError] = useState<string | null>(null);
  const [activeParetoId, setActiveParetoId] = useState<string | null>(null);

  const quoteSeqRef = useRef<number>(0);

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

  // Compute active HITL overrides (excluded_actions for REJECTED, node_caps for MODIFIED)
  const hitlOverrides = useMemo(() => {
    const excluded: string[] = [];
    const caps: Record<string, Record<string, number>> = {};
    plan.actions.forEach((a, idx) => {
      const dispKey = actionDispKeys[idx];
      const st = dispositions[dispKey]?.status ?? "PENDING";
      if (st === "REJECTED") {
        excluded.push(makeSolverActionKey(a));
      } else if (st === "MODIFIED") {
        const capVal = modifiedCaps[dispKey] ?? Math.max(10, Math.round(a.tons * 0.5));
        if (!caps[a.node_id]) caps[a.node_id] = {};
        const prev = caps[a.node_id][a.measure_type];
        caps[a.node_id][a.measure_type] = prev != null ? Math.min(prev, capVal) : capVal;
      }
    });
    return {
      excludedActions: Array.from(new Set(excluded)).sort(),
      nodeCaps: caps,
      hasOverrides: excluded.length > 0 || Object.keys(caps).length > 0,
    };
  }, [plan.actions, actionDispKeys, dispositions, modifiedCaps]);

  const overrideSig = useMemo(
    () =>
      JSON.stringify({
        rid: plan.region_id,
        req: request,
        ex: hitlOverrides.excludedActions,
        caps: hitlOverrides.nodeCaps,
      }),
    [plan.region_id, request, hitlOverrides]
  );

  // Live LATCH quote recalculation whenever dispatcher marks REJECTED / MODIFIED
  useEffect(() => {
    setCommitError(null);
    setCommittedQuoteId(null);
    if (!hitlOverrides.hasOverrides) {
      setHitlQuote(null);
      setQuoteError(null);
      setQuoteLoading(false);
      return;
    }

    const controller = new AbortController();
    const seq = ++quoteSeqRef.current;
    setQuoteLoading(true);
    setQuoteError(null);

    void api
      .postHitlQuote(
        plan.region_id,
        {
          scenario: request.scenario,
          water_drop_cm: request.water_drop_cm,
          early_warning_days: request.early_warning_days,
          storm_disruption: request.storm_disruption,
          allow_lighterage: request.allow_lighterage,
          allow_winter_road: request.allow_winter_road,
          excluded_actions: hitlOverrides.excludedActions,
          node_caps: hitlOverrides.nodeCaps,
        },
        controller.signal
      )
      .then((q) => {
        if (seq !== quoteSeqRef.current) return;
        setHitlQuote(q);
        setRedReasonCode("");
        setRedReasonText("");
      })
      .catch((err) => {
        if (controller.signal.aborted || seq !== quoteSeqRef.current) return;
        setQuoteError(err instanceof Error ? err.message : "Ошибка расчёта LATCH quote");
      })
      .finally(() => {
        if (seq === quoteSeqRef.current) setQuoteLoading(false);
      });

    return () => {
      controller.abort();
    };
  }, [overrideSig, hitlOverrides.hasOverrides]);

  // Reset Pareto preview when switching region or base solver params
  useEffect(() => {
    setParetoData(null);
    setParetoError(null);
    setActiveParetoId(null);
  }, [plan.region_id, request.scenario, request.water_drop_cm, request.early_warning_days, request.allow_lighterage, request.allow_winter_road, request.storm_disruption]);

  const handleCommitLatch = async (isRed: boolean) => {
    if (!hitlQuote) return;
    if (isRed && !redReasonCode) {
      setCommitError("Для красного шлюза выберите причину отклонения/корректировки.");
      return;
    }
    setCommitLoading(true);
    setCommitError(null);
    try {
      const idempotencyKey = `latch-${plan.region_id}-${hitlQuote.quote_id}-${hitlQuote.plan_sha256.slice(0, 12)}`;
      const committed = await api.postHitlCommit(plan.region_id, {
        quote_id: hitlQuote.quote_id,
        expected_plan_sha256: hitlQuote.plan_sha256,
        idempotency_key: idempotencyKey,
        approved_by: "Диспетчер штаба 411-ФЗ",
        ...(isRed
          ? {
              reason_code: redReasonCode,
              reason_text: redReasonText.trim() || LATCH_REASON_LABEL_MAP[redReasonCode] || redReasonCode,
              confirm_red_override: true,
            }
          : {
              reason_code: "GREEN_1CLICK",
              reason_text: "Зелёный коридор Anti-Approval-Fatigue (Δ < 5%, без потерь Cat-1)",
            }),
      });
      if (committed.entry) {
        addLatchEntry(committed.entry);
      }
      setCommittedQuoteId(hitlQuote.quote_id);
      const committedPlan = committed.committed_plan ?? hitlQuote.quoted_plan;
      if (committedPlan && onApplyFlowOverride) {
        onApplyFlowOverride(
          planToFlowSnapshot(
            committedPlan,
            "latch",
            `LATCH #${hitlQuote.plan_sha256.slice(0, 8)}`
          )
        );
      }
    } catch (err) {
      setCommitError(err instanceof Error ? err.message : "Ошибка фиксации LATCH commit");
    } finally {
      setCommitLoading(false);
    }
  };

  const handleLoadPareto = async () => {
    setParetoLoading(true);
    setParetoError(null);
    try {
      const resp = await api.postParetoPortfolio(plan.region_id, {
        scenario: request.scenario,
        water_drop_cm: request.water_drop_cm,
        early_warning_days: request.early_warning_days,
        storm_disruption: request.storm_disruption,
        allow_lighterage: request.allow_lighterage,
        allow_winter_road: request.allow_winter_road,
        ...(hitlOverrides.excludedActions.length > 0
          ? { excluded_actions: hitlOverrides.excludedActions }
          : {}),
        ...(Object.keys(hitlOverrides.nodeCaps).length > 0
          ? { node_caps: hitlOverrides.nodeCaps }
          : {}),
      });
      setParetoData(resp);
    } catch (err) {
      setParetoError(err instanceof Error ? err.message : "Не удалось построить Парето-портфель");
    } finally {
      setParetoLoading(false);
    }
  };

  const handleCopySha = async (sha: string) => {
    try {
      await navigator.clipboard.writeText(sha);
      setCopiedSha(true);
      setTimeout(() => setCopiedSha(false), 1500);
    } catch {
      /* ignore */
    }
  };

  const levers = counterfactuals?.levers ?? plan.counterfactuals ?? [];
  const cfProvenance = counterfactuals?.provenance ?? plan.summary.provenance ?? "MODEL";
  const maxAbsImpact = Math.max(1, ...levers.map((l) => Math.abs(l.cost_saving_mln_rub)));

  const dispSummary = summarizeDispositions(plan.region_id, plan.actions, dispositions);

  const isStressScenario = request.water_drop_cm >= 20;

  const handleToggleScenario = () => {
    if (isStressScenario) {
      onChangeRequest({
        ...request,
        scenario: "baseline",
        water_drop_cm: 0,
        early_warning_days: Math.min(request.early_warning_days, 14),
      });
    } else {
      onChangeRequest({
        ...request,
        scenario: "baseline",
        water_drop_cm: 20,
        early_warning_days: Math.min(request.early_warning_days, 14),
      });
    }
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
              Находить, объяснять, предлагать · советчик диспетчера (Shadow Mode)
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
              Заблаговременность: <strong className="mono">{Math.min(request.early_warning_days, 14)} сут</strong>
            </span>
            <input
              type="range"
              min={5}
              max={14}
              step={1}
              value={Math.min(request.early_warning_days, 14)}
              aria-label="Заблаговременность предупреждения, суток (не более 14)"
              onChange={(e) => onChangeRequest({ ...request, early_warning_days: Math.min(14, Number(e.target.value)) })}
            />
          </label>
        </div>

        <div className="sim-toggles">
          <button
            type="button"
            className={`toggle-chip ${isStressScenario ? "on" : ""}`}
            onClick={handleToggleScenario}
          >
            {isStressScenario ? "Сценарий: Стресс (−20%)" : `Сценарий: ${currentScenarioLabel}`}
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
              <span className="badge badge-success" style={{ fontSize: 13 }}>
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
            {(s.deferred_tons ?? 0) > 0
              ? ` · отложено до следующего прогноза: ${fmt(s.deferred_tons ?? 0)} т`
              : ""}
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

      {/* Killer Feature #1: HiGHS MILP Decision Proof Matrix, Rejected Measures, Shadow Prices & Applicability Boundaries */}
      <DecisionProofPanel plan={plan} provenance={provenance} forecast={forecast} />

      {/* QD-Rec Opt-In Pareto Portfolio (3-4 Non-Dominated HiGHS Strategies) */}
      <div className="card pareto-card" data-testid="pareto-portfolio-card">
        <div className="card-head" style={{ marginBottom: paretoData || paretoError ? 10 : 0 }}>
          <div>
            <h3 className="card-title">
              <GitBranch size={14} style={{ color: "var(--accent-primary)" }} />
              Парето-портфель альтернатив (QD-Rec)
            </h3>
            <div className="card-sub">
              3–4 структурно разных плана HiGHS с компромиссами из LP dual shadow prices
            </div>
          </div>
          <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
            {activeParetoId && onResetFlowOverride && (
              <button
                type="button"
                className="btn btn-xs"
                onClick={() => {
                  setActiveParetoId(null);
                  onResetFlowOverride();
                }}
              >
                Сброс с карты
              </button>
            )}
            <button
              type="button"
              className="btn btn-primary btn-xs"
              data-testid="pareto-load-btn"
              onClick={() => void handleLoadPareto()}
              disabled={paretoLoading}
            >
              <RefreshCw size={11} className={paretoLoading ? "spin" : ""} />
              {paretoData ? "Обновить Парето" : "Парето-портфель (3 стратегии)"}
            </button>
          </div>
        </div>

        {paretoError && (
          <div className="whatif-error mono" role="alert">
            <AlertTriangle size={13} /> {paretoError}
          </div>
        )}

        {paretoData && paretoData.strategies.length > 0 && (
          <div className="pareto-grid" data-testid="pareto-strategies-grid">
            {paretoData.strategies.map((st) => {
              const isPreview = activeParetoId === st.strategy_id;
              return (
                <div
                  key={st.strategy_id}
                  className={`pareto-strategy-card ${isPreview ? "active" : ""}`}
                  data-testid="pareto-strategy-card"
                  data-strategy-id={st.strategy_id}
                >
                  <div className="row-between" style={{ gap: 6, marginBottom: 4 }}>
                    <strong className="pareto-strategy-title">{st.label_ru}</strong>
                    <span className={`badge ${sloBadgeClass(st.slo_411fz_status)} mono`} style={{ fontSize: 12 }}>
                      SLO {st.slo_411fz_status}
                    </span>
                  </div>
                  <div className="pareto-kpis mono">
                    <span>
                      Бюджет: <strong>{fmt(getParetoCostMln(st))} млн ₽</strong>
                      {st.delta_cost_mln_rub != null && Math.abs(st.delta_cost_mln_rub) >= 0.05 && (
                        <small> ({fmtSigned(st.delta_cost_mln_rub)})</small>
                      )}
                    </span>
                    <span>
                      Авиа: <strong>{getParetoAviaFlights(st)} р.</strong>
                    </span>
                    <span>
                      Кат.1 до льда: <strong>{fmt(getParetoCat1PreFreezePct(st))}%</strong>
                    </span>
                  </div>
                  <div className="pareto-hypothesis">{humanizePlanText(st.hypothesis_ru)}</div>
                  <div className="pareto-foot">
                    {st.plan_sha256 && (
                      <span className="mono pareto-sha" title={st.plan_sha256}>
                        SHA:{st.plan_sha256.slice(0, 8)}
                      </span>
                    )}
                    <button
                      type="button"
                      className={`btn btn-xs ${isPreview ? "btn-primary" : ""}`}
                      data-testid="pareto-apply-map-btn"
                      onClick={() => {
                        setActiveParetoId(st.strategy_id);
                        onApplyFlowOverride?.(paretoStrategyToFlowSnapshot(plan.region_id, st, plan));
                      }}
                    >
                      <MapPin size={11} />
                      {isPreview ? "На карте ✓" : "Применить на карте"}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Decision Journal (411-FZ + physical draft/return checks + Human-in-the-Loop disposition) */}
      {(plan.already_delivered_tons != null || plan.remaining_demand_tons != null) && (
        <div className="card-sub" style={{ marginBottom: 8 }}>
          На дату решения уже доставлено {totalTons(plan.already_delivered_tons)} т · осталось{" "}
          {totalTons(plan.remaining_demand_tons)} т <span className="badge badge-MODEL">MODEL</span>
        </div>
      )}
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

        <div className="segmented" style={{ marginBottom: 12, width: "100%", flexWrap: "wrap", justifyContent: "space-between" }}>
          {[
            ["ALL", "Все"],
            ["CAT1", "1-я кат."],
            ["CAT2", "2-я кат."],
            ["LIGHTERAGE", "Лихтеровка"],
            ["PARTIAL_LOAD", "Недогруз"],
            ["DEFERRED", "Отложено"],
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
          <div className="state-empty">
            <span className="state-desc">По выбранному фильтру мер корректировки нет.</span>
          </div>
        ) : (
          <div className="action-list">
            {filteredActions.map(({ action: a, origIdx, dispKey }) => {
              const hasDraftCheck = (a.required_draft_cm ?? 0) > 0 && (a.physical_depth_cm ?? 0) > 0;
              const hasReturnCheck = (a.required_empty_draft_cm ?? 0) > 0 && (a.return_depth_cm ?? 0) > 0;
              const dispStatus: DispositionStatus = dispositions[dispKey]?.status ?? "PENDING";

              const toggleDisposition = (target: DispositionStatus) => {
                const next: DispositionStatus = dispStatus === target ? "PENDING" : target;
                setStatus(dispKey, next);
                if (next === "MODIFIED" && modifiedCaps[dispKey] == null) {
                  setModifiedCaps((prev) => ({
                    ...prev,
                    [dispKey]: Math.max(10, Math.round(a.tons * 0.5)),
                  }));
                }
              };

              return (
                <div
                  key={`${a.node_id}-${a.measure_type}-${origIdx}`}
                  className={`action-card disp-${dispStatus.toLowerCase()}`}
                  data-action-key={makeSolverActionKey(a)}
                >
                  <div className="row-between">
                    <strong
                      style={{ fontSize: 14.5 }}
                      title={
                        a.measure_type === "PARTIAL_LOAD"
                          ? "Недогруз: судно берёт часть груза, чтобы уменьшить осадку и пройти мелкие участки"
                          : a.measure_type === "DEFERRED"
                            ? "Отложено до следующего 14-суточного прогноза (объём перераспределяется в ежедневном цикле)"
                            : undefined
                      }
                    >
                      {a.measure_type === "PARTIAL_LOAD" ? "Недогруз" : a.measure_label_ru}
                    </strong>
                    <span className="mono" style={{ fontSize: 13, fontWeight: 600 }}>
                      {fmt(a.tons)} т · {fmt(a.cost_mln_rub)} млн ₽
                    </span>
                  </div>
                  {/* Anchor badges (category + ML v3 load/deferred + draft check); dates in quiet telemetry */}
                  <div className="action-anchor-row">
                    <span className={`badge ${a.cargo_category === 1 ? "badge-success" : "badge-warning"}`}>
                      Кат. {a.cargo_category} (411-ФЗ)
                    </span>
                    {a.measure_type === "DEFERRED" && (
                      <span
                        className="badge badge-warning"
                        data-testid="deferred-measure-badge"
                        title="В разовом плане на горизонте ≤ 14 сут объём отложен до следующего обновления прогноза"
                      >
                        Отложено (≤ 14 сут)
                      </span>
                    )}
                    {a.load_fraction != null && (
                      <span className="badge badge-MODEL" title="Доля вместимости судна, занятая грузом">
                        Загрузка {Math.round(a.load_fraction * 100)}%
                      </span>
                    )}
                    {hasDraftCheck && (
                      <span className="badge badge-success mono">
                        <Check size={11} /> {a.physical_depth_cm} ≥ {a.required_draft_cm} см
                      </span>
                    )}
                  </div>
                  <div className="telemetry-line action-telemetry">
                    <span>
                      срок <strong>{a.lead_time_days} сут</strong>
                    </span>
                    {a.departure_date && (
                      <span>
                        отпр. <strong>{a.departure_date}</strong>
                      </span>
                    )}
                    {a.arrival_date && (
                      <span>
                        приб. <strong>{a.arrival_date}</strong>
                      </span>
                    )}
                    {(a.voyages_count ?? 0) > 0 && (
                      <span>
                        <strong>{a.voyages_count}</strong> рейс.
                      </span>
                    )}
                    {hasReturnCheck && (
                      <span>
                        возврат <strong>{a.return_depth_cm} ≥ {a.required_empty_draft_cm} см</strong> ✓
                      </span>
                    )}
                    <span className="telemetry-prov">{a.provenance}</span>
                  </div>
                  <div className="meta-line">{humanizePlanText(a.explanation_ru)}</div>
                  {((a.passage_checks?.length ?? 0) > 0 || (a.return_passage_checks?.length ?? 0) > 0) && (
                    <details className="passage-checks">
                      <summary>
                        Проверки участков ({(a.passage_checks?.length ?? 0) + (a.return_passage_checks?.length ?? 0)})
                      </summary>
                      <div className="passage-check-list">
                        {a.passage_checks?.map((check, index) => (
                          <div key={`out-${check.segment_id}-${index}`}>
                            Туда · {check.segment_id} · {check.date}: {check.gate_quantile ?? "p05"}{" "}
                            {Math.round(check.depth_cm ?? check.depth_p05_cm)} см / нужно{" "}
                            {Math.round(check.required_cm)} см{" "}
                            <span className="badge badge-MODEL">MODEL</span>
                          </div>
                        ))}
                        {a.return_passage_checks?.map((check, index) => (
                          <div key={`back-${check.segment_id}-${index}`}>
                            Обратно · {check.segment_id} · {check.date}: {check.gate_quantile ?? "p05"}{" "}
                            {Math.round(check.depth_cm ?? check.depth_p05_cm)} см / нужно{" "}
                            {Math.round(check.required_cm)} см{" "}
                            <span className="badge badge-MODEL">MODEL</span>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}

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

                  {dispStatus === "MODIFIED" && (
                    <div className="hitl-cap-row mono" data-testid="hitl-cap-controls">
                      <span>Лимит меры:</span>
                      <input
                        type="number"
                        min={0}
                        max={Math.round(a.tons)}
                        step={50}
                        className="hitl-cap-input"
                        aria-label={`Лимит тонн для ${a.measure_label_ru}`}
                        value={modifiedCaps[dispKey] ?? Math.max(10, Math.round(a.tons * 0.5))}
                        onChange={(e) => {
                          const v = Math.max(0, Math.min(Math.round(a.tons), Number(e.target.value) || 0));
                          setModifiedCaps((prev) => ({ ...prev, [dispKey]: v }));
                        }}
                      />
                      <span>т из {fmtInt(Math.round(a.tons))} т</span>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() =>
                          setModifiedCaps((prev) => ({ ...prev, [dispKey]: Math.max(10, Math.round(a.tons * 0.5)) }))
                        }
                      >
                        50%
                      </button>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() =>
                          setModifiedCaps((prev) => ({ ...prev, [dispKey]: Math.max(10, Math.round(a.tons * 0.75)) }))
                        }
                      >
                        75%
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Live Closed-Loop LATCH Quote & Anti-Approval-Fatigue Gate (placed below action cards to prevent layout shift) */}
        {(quoteLoading || quoteError || hitlQuote) && (
          <div
            className={`latch-quote-banner ${hitlQuote?.risk_tier === "red" ? "tier-red" : "tier-green"}`}
            data-testid="latch-quote-banner"
            data-risk-tier={hitlQuote?.risk_tier ?? "loading"}
          >
            <div className="row-between" style={{ gap: 6, flexWrap: "wrap" }}>
              <strong className="latch-title">
                {hitlQuote?.risk_tier === "red" ? (
                  <ShieldAlert size={14} style={{ color: "var(--status-danger)" }} />
                ) : (
                  <ShieldCheck size={14} style={{ color: "var(--status-success)" }} />
                )}
                Цена ручного вмешательства (LATCH)
              </strong>
              <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                {hitlQuote && (
                  <span
                    className={`badge ${sloBadgeClass(hitlQuote.slo_411fz_status)} mono`}
                    data-testid="latch-slo-badge"
                    style={{ fontSize: 12 }}
                  >
                    SLO 411-ФЗ: {hitlQuote.slo_411fz_status}
                  </span>
                )}
                <span className="badge badge-quiet mono" style={{ fontSize: 12 }}>
                  fgis_write_back=false
                </span>
              </div>
            </div>

            {quoteLoading && (
              <div className="meta-line mono" style={{ marginTop: 4 }}>
                <RefreshCw size={11} className="spin" style={{ verticalAlign: "-1px", marginRight: 5 }} />
                Пересчёт HiGHS MILP с правками диспетчера…
              </div>
            )}

            {quoteError && (
              <div className="whatif-error mono" role="alert" style={{ marginTop: 6 }}>
                <AlertTriangle size={12} /> {quoteError}
              </div>
            )}

            {hitlQuote && !quoteLoading && (
              <>
                <div className="latch-metrics-grid mono">
                  <div className="latch-metric" data-testid="latch-delta-cost">
                    <span className="latch-kicker">Δ бюджет</span>
                    <strong className={hitlQuote.delta_cost_mln_rub > 0.1 ? "danger" : hitlQuote.delta_cost_mln_rub < -0.1 ? "ok" : ""}>
                      {fmtSigned(hitlQuote.delta_cost_mln_rub)} млн ₽ ({fmtSigned(hitlQuote.delta_cost_pct)}%)
                    </strong>
                  </div>
                  <div className="latch-metric" data-testid="latch-delta-avia">
                    <span className="latch-kicker">Δ авиарейсы</span>
                    <strong className={hitlQuote.delta_aviation_flights > 0 ? "danger" : ""}>
                      {fmtSigned(hitlQuote.delta_aviation_flights)} р.
                    </strong>
                  </div>
                  <div className="latch-metric" data-testid="latch-delta-cat1">
                    <span className="latch-kicker">Δ Cat-1 до льда</span>
                    <strong className={hitlQuote.delta_cat1_timely_pre_freeze_pct < -0.05 ? "danger" : "ok"}>
                      {fmtSigned(hitlQuote.delta_cat1_timely_pre_freeze_pct)}%
                    </strong>
                  </div>
                </div>

                <div className="latch-sha-row mono">
                  <span data-testid="latch-plan-sha" title={`Полный SHA-256 плана: ${hitlQuote.plan_sha256}`}>
                    <Lock size={11} /> plan_sha256: <strong>{hitlQuote.plan_sha256.slice(0, 12)}</strong>
                  </span>
                  <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => void handleCopySha(hitlQuote.plan_sha256)}
                      title="Скопировать полный SHA-256"
                    >
                      <Copy size={11} /> {copiedSha ? "Скопирован" : "SHA"}
                    </button>
                    {hitlQuote.quoted_plan && onApplyFlowOverride && (
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() =>
                          onApplyFlowOverride(
                            planToFlowSnapshot(
                              hitlQuote.quoted_plan!,
                              "latch",
                              `Правка LATCH (${fmtSigned(hitlQuote.delta_cost_mln_rub)} млн ₽)`
                            )
                          )
                        }
                      >
                        <MapPin size={11} /> На карте
                      </button>
                    )}
                  </div>
                </div>

                {/* Two-threshold Anti-Approval-Fatigue Gate */}
                {committedQuoteId === hitlQuote.quote_id ? (
                  <div className="latch-committed-msg" data-testid="latch-committed-badge" role="status">
                    <Check size={13} /> Зафиксировано в журнале спорных рейсов (SHA-256 {hitlQuote.plan_sha256.slice(0, 12)}, fgis_write_back=false)
                  </div>
                ) : hitlQuote.risk_tier === "green" && !hitlQuote.requires_reason_confirmation ? (
                  <div className="latch-gate-green" data-testid="latch-green-gate">
                    <span className="meta-line" style={{ marginTop: 0 }}>
                      Зелёный коридор (Δ &lt; 5%, 0 потерь Cat-1) — подтверждение без лишнего трения.
                    </span>
                    <button
                      type="button"
                      className="btn btn-primary btn-xs"
                      data-testid="latch-green-commit-btn"
                      disabled={commitLoading}
                      onClick={() => void handleCommitLatch(false)}
                    >
                      <Check size={12} />
                      {commitLoading ? "Фиксация…" : "Подтвердить в 1 клик (LATCH)"}
                    </button>
                  </div>
                ) : (
                  <div className="latch-gate-red" data-testid="latch-red-gate">
                    <div className="latch-red-head">
                      <ShieldAlert size={13} />
                      <strong>
                        Красный шлюз Anti-Approval-Fatigue
                        {hitlQuote.delta_cost_pct >= 10 ? " (критический рост ≥10%)" : " (Δ ≥ 5% или риск Cat-1)"}
                      </strong>
                    </div>
                    <div className="latch-red-form">
                      <select
                        className="latch-select"
                        data-testid="latch-reason-select"
                        value={redReasonCode}
                        onChange={(e) => setRedReasonCode(e.target.value)}
                        aria-label="Причина красной правки диспетчера"
                      >
                        <option value="">Выберите причину вмешательства…</option>
                        {LATCH_REASON_OPTIONS.map((opt) => (
                          <option key={opt.code} value={opt.code}>
                            {opt.label_ru}
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        className="latch-comment-input"
                        data-testid="latch-reason-comment"
                        placeholder="Комментарий для журнала спорных рейсов (опционально)"
                        value={redReasonText}
                        onChange={(e) => setRedReasonText(e.target.value)}
                      />
                      <div className="latch-red-foot">
                        <span className="mono" style={{ fontSize: 12, color: "var(--text-muted)" }}>
                          Привязка: {hitlQuote.plan_sha256.slice(0, 16)}…
                        </span>
                        <button
                          type="button"
                          className="btn btn-danger btn-xs"
                          data-testid="latch-red-commit-btn"
                          disabled={commitLoading || !redReasonCode}
                          onClick={() => void handleCommitLatch(true)}
                        >
                          <Lock size={11} />
                          {commitLoading ? "Фиксация…" : "Подтвердить с SHA-256 (LATCH)"}
                        </button>
                      </div>
                    </div>
                  </div>
                )}

                {commitError && (
                  <div className="whatif-error mono" role="alert" style={{ marginTop: 6 }}>
                    <AlertTriangle size={12} /> {commitError}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* Committed Disputed Trips Journal (LATCH SHA-256) */}
        {latchJournalEntries.length > 0 && (
          <div className="latch-journal-box" data-testid="latch-disputed-journal">
            <div className="row-between" style={{ marginBottom: 6, gap: 6 }}>
              <strong style={{ fontSize: 14, display: "inline-flex", alignItems: "center", gap: 5 }}>
                <Lock size={12} /> Журнал спорных рейсов (LATCH SHA-256)
              </strong>
              <span className="badge badge-quiet mono" style={{ fontSize: 12 }}>
                Записей: {latchJournalEntries.length} · fgis_write_back=false
              </span>
            </div>
            <div className="latch-journal-list">
              {latchJournalEntries.slice(0, 6).map((entry, idx) => (
                <div
                  key={entry.commit_id ?? entry.idempotency_key ?? `${entry.quote_id}-${idx}`}
                  className="latch-journal-row"
                  data-testid="latch-journal-entry"
                >
                  <div className="row-between" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className="mono" style={{ fontWeight: 600, fontSize: 12.5 }} title={entry.plan_sha256}>
                      SHA:{entry.plan_sha256.slice(0, 12)}
                    </span>
                    <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                      <span className={`badge ${entry.risk_tier === "red" ? "badge-danger" : "badge-success"} mono`} style={{ fontSize: 12 }}>
                        {entry.risk_tier.toUpperCase()}
                      </span>
                      <span className={`badge ${sloBadgeClass(entry.slo_411fz_status)} mono`} style={{ fontSize: 12 }}>
                        SLO {entry.slo_411fz_status}
                      </span>
                    </div>
                  </div>
                  <div className="meta-line mono" style={{ marginTop: 2, fontSize: 12.5 }}>
                    Δ {fmtSigned(entry.delta_cost_mln_rub)} млн ₽ ({fmtSigned(entry.delta_cost_pct)}%) · авиа {fmtSigned(entry.delta_aviation_flights)} р. · Cat-1 {fmtSigned(entry.delta_cat1_timely_pre_freeze_pct)}%
                  </div>
                  {(entry.reason_code || entry.reason_text) && (
                    <div className="meta-line" style={{ marginTop: 2, fontSize: 12.5 }}>
                      Причина: <strong>{LATCH_REASON_LABEL_MAP[entry.reason_code ?? ""] ?? entry.reason_code ?? "—"}</strong>
                      {entry.reason_text && entry.reason_text !== LATCH_REASON_LABEL_MAP[entry.reason_code ?? ""]
                        ? ` — ${entry.reason_text}`
                        : ""}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </>
  );
}
