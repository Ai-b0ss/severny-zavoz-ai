import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Play, ShieldAlert, X } from "lucide-react";
import {
  api,
  isStorageUnavailableError,
  type HitlQuoteResponse,
  type ParetoPortfolioResponse,
  type ParetoStrategy,
  type RerouteAction,
} from "../../api/client";
import { idempotencyKey, OpsApiError, opsApi, runJob, type ComparisonTotals, type Objective, type PlanComparison, type Recommendation } from "../../api/ops";
import { useOps } from "../../ops/context";
import { humanizePlanText } from "../../ops/labels";
import { RIVERS, fmtNum, newId, nodeMatchesFilter } from "../../ops/model";
import { MEASURE_RU, groupByTransport, type CargoOnlyGroup, type TransportGroup } from "../../ops/transport";
import { DecisionPassport411 } from "../DecisionPassport411";
import { BorderBeam } from "../fx/Effects";
import { TransportLoadIcon } from "../TransportLoadIcon";
import { Card, ErrorNote, HqHeader } from "./ui";

type Goal = "volume" | "cost" | "risk" | "balanced";

/** Status of the 411-FZ service-level check in plain words. */
const SLO_RU: Record<string, string> = { PASS: "в норме", OK: "в норме", WARN: "под риском", FAIL: "нарушение", BREACH: "нарушение" };

/** Each goal selects a strategy of the HiGHS ε-constraint Pareto portfolio (fixed 14-day horizon). */
const GOALS: Array<{ id: Goal; label: string; strategy: string; hint: string }> = [
  { id: "volume", label: "Максимизация объёма доставки", strategy: "max_cat1_pre_freeze", hint: "Максимум своевременного завоза до ледостава" },
  { id: "cost", label: "Минимизация стоимости", strategy: "min_budget", hint: "Минимальный совокупный бюджет" },
  { id: "risk", label: "Снижение зависимости от авиации", strategy: "min_aviation", hint: "Приоритет наземных и речных перевозок" },
  { id: "balanced", label: "Сбалансированное решение", strategy: "balanced_resilient", hint: "Резерв провозной способности барж" },
];

type MeasureKey = "reallocate" | "load" | "lighterage" | "aviation" | "winter";
const MEASURES: Array<{ id: MeasureKey; label: string; hint: string }> = [
  { id: "reallocate", label: "Перераспределение судов", hint: "Перенаправление судов между участками бассейна" },
  { id: "load", label: "Изменение загрузки", hint: "Частичная загрузка судна под фактическую осадку на перекате" },
  { id: "lighterage", label: "Перевалка на баржи", hint: "Лихтеровка и паузка на мелкосидящие баржи" },
  { id: "aviation", label: "Авиадоставка", hint: "Экстренный авиамост Ан-26 (крайняя мера)" },
  { id: "winter", label: "Зимники", hint: "Доставка по автозимнику после ледостава" },
];

/** Goal of the form → objective of the HQ server optimiser. */
const OBJECTIVE: Record<Goal, Objective> = { volume: "max_delivery", cost: "min_cost", risk: "min_risk", balanced: "balanced" };

/** Order-free fingerprint of a plan: where, how, which category and how many tonnes. */
function planSignature(actions: RerouteAction[]): string {
  return actions
    .map((a) => `${a.node_id}|${a.measure_type}|${a.cargo_category}|${Math.round(a.tons)}`)
    .sort()
    .join(";");
}

interface RunResult {
  /** Immutable plan saved by the HQ server (null when the server storage is off). */
  serverPlanId: string | null;
  portfolio: ParetoPortfolioResponse;
  wallMs: number;
  settings: string;
  goal: Goal;
  regionId: string;
  /** Decision date the portfolio was computed for (the date selected in the HQ header). */
  asOfDate: string | null;
  excluded: string[];
  allowLighterage: boolean;
  allowWinter: boolean;
}

export function OptimizationTab() {
  const ops = useOps();
  const { bundles, filter, optimizationTarget } = ops;
  const [regionId, setRegionId] = useState<string>(
    optimizationTarget?.regionId ?? (filter === "all" ? RIVERS[0].regionId : RIVERS.find((r) => r.key === filter)!.regionId)
  );
  useEffect(() => {
    if (optimizationTarget) setRegionId(optimizationTarget.regionId);
  }, [optimizationTarget]);
  useEffect(() => {
    if (filter !== "all") setRegionId(RIVERS.find((r) => r.key === filter)!.regionId);
  }, [filter]);

  const b = bundles[regionId];
  const [goal, setGoal] = useState<Goal>("balanced");
  const [budgetPct, setBudgetPct] = useState(10);
  const [allowed, setAllowed] = useState<Record<MeasureKey, boolean>>({ reallocate: true, load: true, lighterage: true, aviation: true, winter: true });
  const settings = JSON.stringify([regionId, ops.date, goal, budgetPct, allowed]);
  const [lastRun, setResult] = useState<RunResult | null>(null);
  const result = lastRun?.settings === settings ? lastRun : null;
  const [quote, setQuote] = useState<HitlQuoteResponse | null>(null);
  const [localAcceptOpen, setLocalAcceptOpen] = useState(false);
  const [reason, setReason] = useState("");
  const [confirmRed, setConfirmRed] = useState(false);
  const [rejectOpen, setRejectOpen] = useState(false);
  const [decision, setDecision] = useState<string | null>(null);
  useEffect(() => {
    setRejectOpen(false);
    setConfirmRed(false);
    setReason("");
    setQuote(null);
    setLocalAcceptOpen(false);
    setDecision(null);
  }, [settings]);

  const nodeIds = useMemo(() => (b?.region?.nodes ?? []).map((n) => n.node_id), [b?.region]);
  const excluded = useMemo(() => {
    const out: string[] = [];
    for (const id of nodeIds) {
      if (!allowed.reallocate) out.push(`${id}:REALLOCATE_VESSEL`);
      if (!allowed.load) out.push(`${id}:PARTIAL_LOAD`);
      if (!allowed.aviation) out.push(`${id}:AVIATION_LAST_RESORT`);
    }
    return out;
  }, [nodeIds, allowed]);

  const queryClient = useQueryClient();
  const active = useRef<AbortController | null>(null);
  const retryKey = useRef<{ settings: string; key: string } | null>(null);
  const [elapsed, setElapsed] = useState(0);
  // The first solve after an Amvera restart can take over 17 seconds.
  const limit = 45;

  useEffect(() => () => active.current?.abort(), [settings]);

  const run = useMutation({
    // A paused offline mutation would never start its deadline on mobile.
    networkMode: "always",
    retry: false,
    mutationFn: async (controller: AbortController): Promise<RunResult> => {
      const { signal } = controller;
      const started = Date.now();
      let expired = false;
      const stopAtDeadline = () => {
        if (Date.now() - started >= limit * 1000) {
          expired = true;
          controller.abort();
        }
      };
      const timer = window.setInterval(() => {
        setElapsed(Math.floor((Date.now() - started) / 1000));
        stopAtDeadline();
      }, 1000);
      document.addEventListener("visibilitychange", stopAtDeadline);
      try {
        if (signal.aborted) throw new DOMException("Ожидание остановлено", "AbortError");
        if (retryKey.current?.settings !== settings) {
          retryKey.current = { settings, key: idempotencyKey("opt") };
        }
        const key = retryKey.current.key;
        const t0 = performance.now();
        const asOfDate = ops.date ?? null;
        // The HQ server solves and stores the plan for the date (job), the portfolio gives the alternatives
        const serverJob =
          ops.server.ready && ops.date
            ? runJob({
                kind: "optimization",
                region_id: regionId,
                as_of_date: ops.date,
                idempotency_key: key,
                parameters: {
                  objective: OBJECTIVE[goal],
                  max_budget_increase_pct: budgetPct,
                  early_warning_days: 14,
                  excluded_actions: excluded,
                  allow_lighterage: allowed.lighterage,
                  allow_winter_road: allowed.winter,
                  allow_aviation: allowed.aviation,
                  allow_partial_load: allowed.load,
                  allow_reallocation: allowed.reallocate,
                },
              }, undefined, signal)
            : Promise.resolve(null);
        // A transport can stay pending even after abort (e.g. a suspended webview).
        // Bound the UI wait independently of the transport's cancellation response.
        const stopped = new Promise<never>((_, reject) => {
          signal.addEventListener("abort", () => reject(new DOMException("Ожидание остановлено", "AbortError")), { once: true });
        });
        const requests = Promise.all([
          api.postParetoPortfolio(regionId, {
            as_of_date: asOfDate,
            excluded_actions: excluded,
            allow_lighterage: allowed.lighterage,
            allow_winter_road: allowed.winter,
          }, signal),
          serverJob,
        ]);
        const [portfolio, job] = await Promise.race([requests, stopped]);
        if (signal.aborted) throw new DOMException("Ожидание остановлено", "AbortError");
        retryKey.current = null;
        const serverPlanId = job?.result_ref?.type === "plan" ? job.result_ref.id : null;
        return { settings, serverPlanId, portfolio, wallMs: performance.now() - t0, goal, regionId, asOfDate, excluded, allowLighterage: allowed.lighterage, allowWinter: allowed.winter };
      } catch (error) {
        if (expired) throw new Error(`Сервер не ответил за ${limit} с. Проверьте соединение и повторите расчёт.`);
        if (signal.aborted) throw new Error("Ожидание остановлено.");
        controller.abort();
        if (error instanceof TypeError) throw new Error("Нет связи с сервером. Проверьте интернет и повторите расчёт.");
        throw error;
      } finally {
        window.clearInterval(timer);
        document.removeEventListener("visibilitychange", stopAtDeadline);
        if (active.current === controller) active.current = null;
      }
    },
    onSuccess: (r) => {
      if (!r.serverPlanId) queryClient.setQueryData(["hq-portfolio", r.settings], r);
      setResult(r);
      setQuote(null);
      setLocalAcceptOpen(false);
      setDecision(null);
      if (r.serverPlanId) {
        ops.server.refresh();
        return;
      }
      ops.addJournal({
        kind: "run",
        regionId: r.regionId,
        title: "Запуск оптимизации плана",
        detail: `Цель: ${GOALS.find((g) => g.id === r.goal)?.label}; исключено мер: ${r.excluded.length}; баржи ${r.allowLighterage ? "да" : "нет"}, зимники ${r.allowWinter ? "да" : "нет"}`,
      });
    },
  });

  const start = () => {
    if (active.current || !b?.region || !ops.date) return;
    const controller = new AbortController();
    active.current = controller;
    setElapsed(0);
    run.mutate(controller);
  };

  // Reopening the tab can reuse a recent read-only comparison. Manual runs always refresh.
  const autoRanForRef = useRef<string | null>(null);
  useEffect(() => {
    if (!b?.region || !ops.date || result || run.isPending) return;
    const key = `${regionId}:${ops.date ?? ""}`;
    if (autoRanForRef.current === key) return;
    autoRanForRef.current = key;
    const cache = queryClient.getQueryState<RunResult>(["hq-portfolio", settings]);
    if (!ops.server.ready && cache?.data && Date.now() - cache.dataUpdatedAt < 300_000) {
      setResult(cache.data);
      return;
    }
    start();
  }, [regionId, ops.date, b?.region, result, run, settings, queryClient, ops.server.ready]);

  const strategies = result?.portfolio.strategies ?? [];
  const goalSpec = GOALS.find((g) => g.id === (result?.goal ?? goal))!;
  const chosen: ParetoStrategy | null = strategies.find((s) => s.strategy_id === goalSpec.strategy) ?? null;
  const overBudget = chosen?.delta_cost_pct != null && chosen.delta_cost_pct > budgetPct;
  const inBudgetAlt =
    overBudget && strategies.length
      ? [...strategies].filter((s) => (s.delta_cost_pct ?? 0) <= budgetPct).sort((a, b2) => (b2.delta_cat1_timely_pre_freeze_pct ?? 0) - (a.delta_cat1_timely_pre_freeze_pct ?? 0))[0] ?? null
      : null;

  const matchingNodes = (b?.forecast?.nodes ?? []).filter((n) => nodeMatchesFilter(n.river, filter));
  const targetNode =
    matchingNodes.find((n) => n.node_id === optimizationTarget?.nodeId) ??
    matchingNodes.sort((x, y) => y.disruption_probability - x.disruption_probability)[0] ??
    null;

  // With the HQ server on, the page shows the plan it solved and stored for the date against its own
  // baseline; the strategy portfolio is the offline fallback
  const srvId = result?.serverPlanId ?? null;
  const srvCmp = useQuery({ queryKey: ["ops-cmp", srvId], queryFn: () => opsApi.comparison(srvId!), enabled: Boolean(srvId), retry: false });
  const srvPlan = useQuery({ queryKey: ["ops-plan", srvId], queryFn: () => opsApi.plan(srvId!), enabled: Boolean(srvId) });
  const srvBaseId = srvCmp.data?.baseline_plan_id ?? null;
  const srvBase = useQuery({ queryKey: ["ops-plan", srvBaseId], queryFn: () => opsApi.plan(srvBaseId!), enabled: Boolean(srvBaseId) });
  const srvTotals = srvCmp.data?.status === "available" ? srvCmp.data.totals : null;
  const server = srvTotals && srvPlan.data && srvBase.data ? { totals: srvTotals, before: srvBase.data.plan.actions, after: srvPlan.data.plan.actions } : null;
  const serverLoading = Boolean(srvId) && !server && !srvCmp.isError && srvCmp.data?.status !== "comparison_unavailable" && !srvPlan.isError && !srvBase.isError;

  // Offline «До» must be the current plan on the same decision date as the portfolio, not the default issue date.
  const resultDate = result?.regionId === regionId ? result.asOfDate : null;
  const beforePlanQ = useQuery({
    queryKey: ["ops-plan-at", regionId, resultDate],
    queryFn: () =>
      api.reroute(
        regionId,
        {
          water_drop_cm: 0,
          early_warning_days: 14,
          storm_disruption: true,
          allow_lighterage: true,
          allow_winter_road: true,
          scenario: "baseline",
          as_of_date: resultDate,
        },
        "all"
      ),
    enabled: Boolean(resultDate),
    staleTime: 300_000,
  });
  const offlineBefore = resultDate ? beforePlanQ.data : b?.plan;

  const beforeActions = server ? server.before : offlineBefore?.actions ?? [];
  const afterActions = server ? server.after : chosen?.actions ?? null;
  const tot = server?.totals;
  const diff = (k: keyof ComparisonTotals) => (tot && tot.after[k] != null && tot.before[k] != null ? tot.after[k]! - tot.before[k]! : null);
  const delta = tot
    ? {
        cost: diff("transport_cost_mln_rub"),
        costPct: tot.before.transport_cost_mln_rub ? (100 * (diff("transport_cost_mln_rub") ?? 0)) / tot.before.transport_cost_mln_rub : null,
        flights: diff("aviation_flights_count"),
        cat1: diff("cat1_timely_pre_freeze_pct"),
      }
    : chosen
      ? { cost: chosen.delta_cost_mln_rub, costPct: chosen.delta_cost_pct ?? null, flights: chosen.delta_aviation_flights ?? null, cat1: chosen.delta_cat1_timely_pre_freeze_pct ?? null }
      : null;
  const beforeTitle = server
    ? srvCmp.data?.comparison_basis === "saved_plan"
      ? "До · ранее сохранённый план"
      : "До · завоз без прогноза глубин"
    : "До · действующий план системы";
  const afterTitle = server ? "После · план системы по прогнозу" : `После · ${chosen?.label_ru ?? ""}`;

  const before = useMemo(() => groupByTransport(beforeActions, b?.region), [beforeActions, b?.region]);
  const after = useMemo(() => (afterActions ? groupByTransport(afterActions, b?.region) : null), [afterActions, b?.region]);
  // A goal can land on the very plan it is compared with: then there is nothing to change
  const unchanged = Boolean(afterActions && Math.abs(delta?.cost ?? 0) < 0.05 && planSignature(afterActions) === planSignature(beforeActions));

  const quoteMut = useMutation({
    mutationFn: () =>
      api.postHitlQuote(regionId, {
        as_of_date: result ? result.asOfDate : ops.date ?? null,
        excluded_actions: result?.excluded ?? excluded,
        allow_lighterage: result?.allowLighterage ?? allowed.lighterage,
        allow_winter_road: result?.allowWinter ?? allowed.winter,
      }),
    onSuccess: (q) => {
      if (ops.opsStorageReady === null) ops.reportOpsStorageReady(true);
      setQuote(q);
      setLocalAcceptOpen(false);
      setConfirmRed(false);
    },
    onError: (err) => {
      if (isStorageUnavailableError(err)) {
        ops.reportOpsStorageReady(false);
        setLocalAcceptOpen(true);
        setRejectOpen(false);
      }
    },
  });
  const handleAcceptClick = () => {
    setRejectOpen(false);
    if (ops.opsStorageReady === false) {
      setLocalAcceptOpen(true);
      return;
    }
    quoteMut.mutate();
  };
  const commitLocalAccept = () => {
    if (!chosen) return;
    setDecision("Решение записано в журнал действий. В государственные системы ничего не отправляется.");
    ops.addJournal({
      kind: "decision",
      regionId,
      title: `Рекомендация принята: ${goalSpec.label}`,
      detail: `Стратегия ${chosen.label_ru}; требования 411-ФЗ — ${SLO_RU[chosen.slo_411fz_status] ?? chosen.slo_411fz_status}${reason.trim() ? `; ${reason.trim()}` : ""}`,
    });
    if (optimizationTarget?.alertId) {
      const a = ops.alerts.find((x) => x.id === optimizationTarget.alertId);
      if (a) ops.setAlertStatus(a, "decided", `Принята рекомендация «${goalSpec.label}»`);
    }
    setLocalAcceptOpen(false);
    setReason("");
  };
  const commitMut = useMutation({
    mutationFn: () => {
      if (!quote || !chosen) throw new Error("Нет котировки");
      const red = quote.risk_tier === "red" || quote.requires_reason_confirmation;
      return api.postHitlCommit(regionId, {
        quote_id: quote.quote_id,
        expected_plan_sha256: quote.plan_sha256,
        idempotency_key: newId(),
        approved_by: "Диспетчер штаба",
        reason_code: red ? `GOAL_${goalSpec.id.toUpperCase()}` : undefined,
        reason_text: `Цель: ${goalSpec.label}; стратегия «${chosen.label_ru}»${reason.trim() ? `; ${reason.trim()}` : ""}`.slice(0, 500),
        confirm_red_override: red ? confirmRed : false,
      });
    },
    onSuccess: (res) => {
      void b.refetchJournal();
      setDecision(`Решение записано в журнал решений (№ ${res.commit_id}). Режим советчика: в государственные системы ничего не отправляется.`);
      ops.addJournal({
        kind: "decision",
        regionId,
        title: `Рекомендация принята: ${goalSpec.label}`,
        detail: `Стратегия ${chosen?.label_ru}; запись № ${res.commit_id}; требования 411-ФЗ — ${SLO_RU[res.slo_411fz_status] ?? res.slo_411fz_status}`,
      });
      if (optimizationTarget?.alertId) {
        const a = ops.alerts.find((x) => x.id === optimizationTarget.alertId);
        if (a) ops.setAlertStatus(a, "decided", `Принята рекомендация «${goalSpec.label}»`);
      }
      setQuote(null);
    },
  });

  const reject = () => {
    if (!reason.trim() || !chosen) return;
    ops.addJournal({
      kind: "decision",
      regionId,
      title: `Рекомендация отклонена: ${goalSpec.label}`,
      detail: `Стратегия ${chosen.label_ru}. Причина: ${reason.trim()}`,
    });
    setDecision("Рекомендация отклонена, причина записана в журнал действий.");
    setRejectOpen(false);
    setReason("");
  };

  const redQuote = quote && (quote.risk_tier === "red" || quote.requires_reason_confirmation);
  const regionOptions = Array.from(new Set(RIVERS.filter((r) => filter === "all" || r.key === filter).map((r) => r.regionId)));

  return (
    <div className="hq-page" data-testid="tab-optimization">
      <HqHeader title="Оптимизация" />
      <div className="grid-1-2">
        <Card title="Параметры" sub={`14 суток · весь бассейн · ${b?.region?.short_name ?? regionId}`} testId="opt-params">
          {regionOptions.length > 1 && (
            <label className="ui-field">
              <span>Бассейн</span>
              <select className="ui-select" value={regionId} onChange={(e) => setRegionId(e.target.value)}>
                {regionOptions.map((id) => (
                  <option key={id} value={id}>
                    {bundles[id]?.region?.short_name ?? id}
                  </option>
                ))}
              </select>
            </label>
          )}
          <fieldset className="goal-set">
            <legend>Цель оптимизации</legend>
            {GOALS.map((g) => (
              <label key={g.id} className={`goal-opt ${goal === g.id ? "is-active" : ""}`}>
                <input type="radio" name="opt-goal" value={g.id} checked={goal === g.id} onChange={() => setGoal(g.id)} data-testid={`goal-${g.id}`} />
                <span>
                  <strong>{g.label}</strong>
                  <small>{g.hint}</small>
                </span>
              </label>
            ))}
          </fieldset>
          <label className="ui-field">
            <span>
              Допустимое увеличение бюджета: <b className="tnum">{budgetPct}%</b> к минимальному
            </span>
            <input type="range" min={0} max={20} step={1} value={budgetPct} onChange={(e) => setBudgetPct(Number(e.target.value))} data-testid="opt-budget" />
          </label>
          <fieldset className="measure-set">
            <legend>Разрешённые меры</legend>
            {MEASURES.map((m) => (
              <label key={m.id} className="check" title={m.hint}>
                <input
                  type="checkbox"
                  checked={allowed[m.id]}
                  onChange={(e) => setAllowed((p) => ({ ...p, [m.id]: e.target.checked }))}
                  data-testid={`measure-${m.id}`}
                />
                <span>{m.label}</span>
              </label>
            ))}
          </fieldset>
          <div className="run-card beam-host" data-testid="opt-run-card" data-running={run.isPending}>
            <BorderBeam active={run.isPending} />
            {run.isPending ? (
              <>
                <span role="status" className="tnum">Сравниваем стратегии · {elapsed} с</span>
                <button type="button" className="ui-btn" data-testid="opt-stop" onClick={() => active.current?.abort()}>
                  Остановить ожидание
                </button>
              </>
            ) : (
              <>
                <button type="button" className="ui-btn ui-btn-primary" onClick={start} disabled={!b?.region || !ops.date} data-testid="opt-run">
                  <Play size={14} aria-hidden="true" /> {run.isError ? "Повторить расчёт" : "Запустить расчёт"}
                </button>
                {!run.isError && <span className="muted small tnum" role="status">
                  {!b?.region || !ops.date ? "Загрузка данных бассейна…" : result ? "Расчёт готов" :
                    lastRun ? "Параметры изменились. Запустите расчёт заново." : "Расчёт ещё не запускался"}
                </span>}
              </>
            )}
          </div>
          {run.isError && <ErrorNote text={run.error instanceof Error ? run.error.message : "Ошибка расчёта"} />}
        </Card>

        <div className="stack">
          {run.isPending ? (
            <Card title="Расчёт плана" testId="opt-pending">
              <p className="muted">
                {elapsed >= 5 ? "После перезапуска сервера первый расчёт может занять больше времени. " : ""}
                Ждём ответ до {limit} с. Рекомендация появится здесь.
              </p>
            </Card>
          ) : run.isError ? null : !result ? (
            <Card title="Рекомендация" testId="opt-empty">
              <p className="muted">Выберите цель и меры, затем запустите расчёт. Оптимальный план рассчитывается на 14 суток по прогнозу глубины.</p>
            </Card>
          ) : !chosen ? (
            <ErrorNote text="Оптимизатор не вернул стратегию для выбранной цели." />
          ) : (
            <>
              <Card
                title={`Рекомендация: ${goalSpec.label}`}
                sub={server ? `${beforeTitle.replace("До · ", "Сравнение: ")} и план системы` : `Стратегия: ${chosen.label_ru}`}
                testId="opt-result"
                action={
                  server ? undefined : (
                    <span className={`slo slo-${chosen.slo_411fz_status}`}>411-ФЗ: {SLO_RU[chosen.slo_411fz_status] ?? chosen.slo_411fz_status}</span>
                  )
                }
              >
                {serverLoading ? (
                  <p className="muted">Загрузка плана сервера…</p>
                ) : unchanged ? (
                  <p className="muted" role="status" data-testid="opt-unchanged">
                    Состав перевозок и стоимость совпадают с действующим планом.
                  </p>
                ) : (
                  <>
                    {!server && <p>{humanizePlanText(chosen.hypothesis_ru)}</p>}
                    <div className="kv-row tnum" data-testid="opt-deltas">
                      <span>Изменение бюджета: <b>{fmtSigned(delta?.cost, 1)} млн ₽ ({fmtSigned(delta?.costPct, 1)}%)</b></span>
                      <span>Изменение авиарейсов: <b>{fmtSigned(delta?.flights, 0)}</b></span>
                      <span>Груз 1-й категории вовремя до ледостава: <b>{fmtSigned(delta?.cat1, 1)} п.п.</b></span>
                    </div>
                  </>
                )}
                {!server && overBudget && (
                  <div className="warn-note" role="status" data-testid="opt-over-budget">
                    <ShieldAlert size={15} aria-hidden="true" /> Стратегия превышает допустимое увеличение бюджета ({budgetPct}%).
                    {inBudgetAlt ? ` В бюджете: «${inBudgetAlt.label_ru}» (+${fmtNum(inBudgetAlt.delta_cost_pct ?? 0, 1)}%).` : " Стратегий в бюджете нет."}
                  </div>
                )}
              </Card>

              {!serverLoading &&
                (unchanged ? (
                  <Card title="Действующий план" testId="before-after">
                    <div className="ba-grid is-single">
                      <BAColumn title="Без изменений" groups={before.groups} cargo={before.cargo} />
                    </div>
                  </Card>
                ) : (
                  <Card title="До / После" testId="before-after">
                    <div className="ba-grid">
                      <BAColumn title={beforeTitle} groups={before.groups} cargo={before.cargo} />
                      <BAColumn title={afterTitle} groups={after?.groups ?? []} cargo={after?.cargo ?? []} />
                    </div>
                  </Card>
                ))}

              {result.serverPlanId && <ServerPlanCard planId={result.serverPlanId} />}

              {targetNode && b.plan && b.forecast && (
                <details className="ui-card hq-card opt-passport-acc" data-testid="opt-passport">
                  <summary className="opt-passport-sum">
                    <span>Почему так: паспорт решения</span>
                    <small>{targetNode.node_name}</small>
                  </summary>
                  <div className="opt-passport-body">
                    <DecisionPassport411 node={targetNode} plan={{ ...b.plan, actions: afterActions ?? b.plan.actions }} forecast={b.forecast} />
                  </div>
                </details>
              )}

              <Card title="Решение диспетчера" testId="opt-decision">
                {decision && (
                  <p className="ok-note" role="status" data-testid="opt-decision-status">
                    <Check size={14} aria-hidden="true" /> {decision}
                  </p>
                )}
                {!quote && !localAcceptOpen ? (
                  <div className="btn-row">
                    <button type="button" className="ui-btn ui-btn-primary" onClick={handleAcceptClick} disabled={quoteMut.isPending} data-testid="opt-accept">
                      <Check size={14} aria-hidden="true" /> {quoteMut.isPending ? "Оценка…" : "Принять"}
                    </button>
                    <button type="button" className="ui-btn" onClick={() => setRejectOpen((v) => !v)} aria-expanded={rejectOpen} data-testid="opt-reject">
                      <X size={14} aria-hidden="true" /> Отклонить
                    </button>
                  </div>
                ) : localAcceptOpen ? (
                  <div className="quote" data-testid="opt-quote">
                    <p>
                      Подтверждение решения: бюджет {fmtNum(chosen.delta_cost_mln_rub, 1)} млн ₽, авиарейсы{" "}
                      {fmtNum(chosen.delta_aviation_flights ?? 0)}, требования 411-ФЗ —{" "}
                      <b>{SLO_RU[chosen.slo_411fz_status] ?? chosen.slo_411fz_status}</b>.
                    </p>
                    <p className="muted small">
                      Серверное хранилище в локальном автономном режиме не подключено — решение фиксируется в локальном журнале браузера без записи во ФГИС.
                    </p>
                    <textarea
                      className="ui-textarea"
                      placeholder="Комментарий диспетчера (необязательно)"
                      value={reason}
                      onChange={(e) => setReason(e.target.value)}
                    />
                    <div className="btn-row">
                      <button type="button" className="ui-btn ui-btn-primary" onClick={commitLocalAccept} data-testid="opt-commit">
                        Подтвердить и записать
                      </button>
                      <button type="button" className="ui-btn" onClick={() => setLocalAcceptOpen(false)}>
                        Отмена
                      </button>
                    </div>
                  </div>
                ) : quote ? (
                  <div className="quote" data-testid="opt-quote">
                    <p>
                      Оценка решения: бюджет {fmtNum(quote.delta_cost_mln_rub, 1)} млн ₽, авиарейсы {fmtNum(quote.delta_aviation_flights)}, требования 411-ФЗ —{" "}
                      <b>{SLO_RU[quote.slo_411fz_status] ?? quote.slo_411fz_status}</b>, уровень <b>{quote.risk_tier === "red" ? "красный" : "зелёный"}</b>.
                    </p>
                    {quote.price_of_override_ru && <p className="muted small">{quote.price_of_override_ru}</p>}
                    {redQuote && (
                      <>
                        <textarea className="ui-textarea" placeholder="Причина решения (обязательно для красного шлюза)" value={reason} onChange={(e) => setReason(e.target.value)} />
                        <label className="check">
                          <input type="checkbox" checked={confirmRed} onChange={(e) => setConfirmRed(e.target.checked)} /> Подтверждаю решение красного уровня
                        </label>
                      </>
                    )}
                    <div className="btn-row">
                      <button
                        type="button"
                        className="ui-btn ui-btn-primary"
                        onClick={() => commitMut.mutate()}
                        disabled={commitMut.isPending || Boolean(redQuote && (!confirmRed || !reason.trim()))}
                        data-testid="opt-commit"
                      >
                        {commitMut.isPending ? "Запись…" : "Подтвердить и записать"}
                      </button>
                      <button type="button" className="ui-btn" onClick={() => setQuote(null)}>
                        Отмена
                      </button>
                    </div>
                  </div>
                ) : null}
                {rejectOpen && !quote && !localAcceptOpen && (
                  <div className="quote">
                    <textarea
                      className="ui-textarea"
                      placeholder="Причина отклонения (пишется в журнал действий)"
                      value={reason}
                      onChange={(e) => setReason(e.target.value)}
                      data-testid="opt-reject-reason"
                    />
                    <button type="button" className="ui-btn" disabled={!reason.trim()} onClick={reject} data-testid="opt-reject-confirm">
                      Отклонить с причиной
                    </button>
                  </div>
                )}
                {((quoteMut.isError && !localAcceptOpen) || commitMut.isError) && (
                  <ErrorNote text={((quoteMut.error ?? commitMut.error) as Error | null)?.message ?? "Не удалось записать решение"} />
                )}
              </Card>
            </>
          )}
        </div>
      </div>
      {targetNode && optimizationTarget?.nodeId === targetNode.node_id && (
        <p className="muted small">Контекст: угроза на участке «{targetNode.node_name}».</p>
      )}
      <FilterNote filterActive={filter !== "all"} actions={chosen?.actions ?? []} />
    </div>
  );
}

function BAColumn({ title, groups, cargo }: { title: string; groups: TransportGroup[]; cargo: CargoOnlyGroup[] }) {
  return (
    <div className="ba-col">
      <h4>{title}</h4>
      {groups.length === 0 && cargo.length === 0 && <p className="muted">Мер нет.</p>}
      <div className="ba-items">
        {groups.map((g) => (
          <div key={g.key} className="ba-item">
            <TransportLoadIcon kind={g.kind} tons={g.tons} capacityTons={g.capacityTons} voyages={g.voyages} />
            <div className="ba-meta tnum">
              <span>{fmtNum(g.tons)} т · {fmtNum(g.voyages)} рейс.</span>
              <span className="muted">вмест. {g.capacityTons == null ? "н/д" : `${fmtNum(g.capacityTons, 2)} т`} · {g.measures.map((m) => MEASURE_RU[m] ?? m).join(", ")}</span>
            </div>
          </div>
        ))}
        {cargo.map((c) => (
          <div key={c.key} className="ba-item cargo-card" data-testid="cargo-only-card">
            <div className="cargo-box tnum">
              <strong>{fmtNum(c.tons)} т</strong>
              <span>{c.label}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function FilterNote({ filterActive, actions }: { filterActive: boolean; actions: RerouteAction[] }) {
  const { filter } = useOps();
  if (!filterActive || !actions.length) return null;
  const n = actions.filter((a) => nodeMatchesFilter(a.river, filter)).length;
  return <p className="muted small">Оптимизация выполняется по бассейну целиком; мер на выбранной реке: {n} из {actions.length}.</p>;
}

/* ------------------------------------------------------------ HQ server plan */

function fmtSigned(v: number | null | undefined, digits = 1): string {
  if (v == null) return "—";
  return `${v > 0 ? "+" : ""}${fmtNum(v, digits)}`;
}

/**
 * The plan saved by the HQ server: «До / После» totals and its recommendations, each accepted
 * (through the same LATCH commit on the server) or rejected with a reason.
 */
function ServerPlanCard({ planId }: { planId: string }) {
  const ops = useOps();
  const qc = useQueryClient();
  const recs = useQuery({ queryKey: ["ops-recs", planId], queryFn: () => opsApi.recommendations(planId) });
  const cmp = useQuery({ queryKey: ["ops-cmp", planId], queryFn: () => opsApi.comparison(planId), retry: false });
  // Reason box: rejecting always needs one; accepting needs one when the server marks the plan as costly
  const [reasonFor, setReasonFor] = useState<{ id: string; decision: "accept" | "reject" } | null>(null);
  const [why, setWhy] = useState("");
  const decide = useMutation({
    mutationFn: (v: { rec: Recommendation; decision: "accept" | "reject"; reason?: string }) =>
      opsApi.decide(v.rec.recommendation_id, {
        decision: v.decision,
        reason: v.reason,
        expected_version: v.rec.version,
        idempotency_key: idempotencyKey("dec"),
      }),
    onError: (err, v) => {
      if (err instanceof OpsApiError && err.code === "red_gate_confirmation_required") setReasonFor({ id: v.rec.recommendation_id, decision: "accept" });
    },
    onSuccess: () => {
      setReasonFor(null);
      setWhy("");
      void qc.invalidateQueries({ queryKey: ["ops-recs", planId] });
      ops.server.refresh();
    },
  });
  const totals = cmp.data?.status === "available" ? cmp.data.totals : null;
  const rows: Array<[string, keyof NonNullable<PlanComparison["totals"]>["before"], string, number]> = [
    ["Выполнение плана", "completion_pct", "%", 1],
    ["Кат. 1 вовремя до ледостава", "cat1_timely_pre_freeze_pct", "%", 1],
    ["Транспортные затраты", "transport_cost_mln_rub", "млн ₽", 1],
    ["Авиарейсы", "aviation_flights_count", "", 0],
    ["Недовоз", "unmet_tons", "т", 0],
  ];
  const items = recs.data?.items ?? [];
  return (
    <Card
      title="Эффект плана"
      sub="До и после оптимизации"
      testId="opt-server-plan"
    >
      {cmp.data?.status === "comparison_unavailable" && <p className="muted">{cmp.data.reason_ru ?? "Сравнение недоступно"}</p>}
      {totals && (
        <table className="reco-table" data-testid="opt-server-totals">
          <thead>
            <tr>
              <th>Показатель</th>
              <th>До</th>
              <th>После</th>
              <th>Изменение</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, key, unit, digits]) => (
              <tr key={key}>
                <td>{label}</td>
                <td className="tnum">{fmtNum(totals.before[key], digits)} {unit}</td>
                <td className="tnum">{fmtNum(totals.after[key], digits)} {unit}</td>
                <td className="tnum">{fmtSigned((totals.after[key] ?? 0) - (totals.before[key] ?? 0), digits)} {unit}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {recs.isLoading && <p className="muted">Загрузка рекомендаций…</p>}
      {items.length > 0 && (
        <ul className="srv-recs" data-testid="opt-server-recs">
          {items.map((r) => (
            <li key={r.recommendation_id} className="srv-rec" data-status={r.status}>
              <div className="srv-rec-head">
                <strong>{humanizePlanText(r.description_ru)}</strong>
                <span className={`srv-rec-status is-${r.status}`}>
                  {r.status === "accepted" ? "Принята" : r.status === "rejected" ? "Отклонена" : "Предложена"}
                </span>
              </div>
              {r.reasons_ru[0] && <p className="muted small">{humanizePlanText(r.reasons_ru[0])}</p>}
              {r.status === "proposed" && (
                <div className="btn-row">
                  <button
                    type="button"
                    className="ui-btn ui-btn-primary ui-btn-sm"
                    disabled={decide.isPending}
                    onClick={() => decide.mutate({ rec: r, decision: "accept" })}
                    data-testid="srv-rec-accept"
                  >
                    <Check size={14} aria-hidden="true" /> Принять
                  </button>
                  <button
                    type="button"
                    className="ui-btn ui-btn-sm"
                    onClick={() =>
                      setReasonFor(reasonFor?.id === r.recommendation_id && reasonFor.decision === "reject" ? null : { id: r.recommendation_id, decision: "reject" })
                    }
                    aria-expanded={reasonFor?.id === r.recommendation_id && reasonFor.decision === "reject"}
                  >
                    <X size={14} aria-hidden="true" /> Отклонить
                  </button>
                </div>
              )}
              {reasonFor?.id === r.recommendation_id && (
                <div className="quote">
                  {reasonFor.decision === "accept" && (
                    <p className="small">Решение заметно увеличивает затраты. Чтобы принять его, укажите причину.</p>
                  )}
                  <textarea
                    className="ui-textarea"
                    placeholder={reasonFor.decision === "accept" ? "Причина принятия" : "Причина отклонения"}
                    value={why}
                    onChange={(e) => setWhy(e.target.value)}
                  />
                  <button
                    type="button"
                    className="ui-btn ui-btn-sm"
                    disabled={!why.trim() || decide.isPending}
                    onClick={() => decide.mutate({ rec: r, decision: reasonFor.decision, reason: why.trim() })}
                  >
                    {reasonFor.decision === "accept" ? "Принять с причиной" : "Отклонить с причиной"}
                  </button>
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
      {!recs.isLoading && items.length === 0 && <p className="muted">Для этого плана нет рекомендаций.</p>}
      {decide.isError && !(decide.error instanceof OpsApiError && decide.error.code === "red_gate_confirmation_required") && (
        <ErrorNote
          text={decide.error instanceof OpsApiError && decide.error.code === "version_conflict" ? "Рекомендацию уже изменили: список обновлён" : "Не удалось записать решение"}
        />
      )}
    </Card>
  );
}
