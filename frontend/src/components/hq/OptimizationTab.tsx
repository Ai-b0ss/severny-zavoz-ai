import { useEffect, useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Check, Play, ShieldAlert, X } from "lucide-react";
import {
  api,
  isStorageUnavailableError,
  type HitlQuoteResponse,
  type ParetoPortfolioResponse,
  type ParetoStrategy,
  type RerouteAction,
} from "../../api/client";
import { useOps } from "../../ops/context";
import { RIVERS, fmtNum, newId, nodeMatchesFilter, sloStatusRu } from "../../ops/model";
import { MEASURE_RU, groupByTransport, type CargoOnlyGroup, type TransportGroup } from "../../ops/transport";
import { DecisionPassport411 } from "../DecisionPassport411";
import { BorderBeam } from "../fx/Effects";
import { TransportLoadIcon } from "../TransportLoadIcon";
import { Card, ErrorNote, HqHeader, ProvTag } from "./ui";

type Goal = "volume" | "cost" | "risk" | "balanced";

/** Each goal selects a strategy of the HiGHS ε-constraint Pareto portfolio (fixed 14-day horizon). */
const GOALS: Array<{ id: Goal; label: string; strategy: string; hint: string }> = [
  { id: "volume", label: "Максимизация объёма доставки", strategy: "max_cat1_pre_freeze", hint: "Максимум своевременного завоза до ледостава" },
  { id: "cost", label: "Минимизация стоимости", strategy: "min_budget", hint: "Минимальный совокупный бюджет" },
  { id: "risk", label: "Минимизация риска срыва", strategy: "min_aviation", hint: "Минимум зависимости от экстренной авиации" },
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

interface RunResult {
  portfolio: ParetoPortfolioResponse;
  wallMs: number;
  goal: Goal;
  regionId: string;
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
  const [result, setResult] = useState<RunResult | null>(null);
  const [quote, setQuote] = useState<HitlQuoteResponse | null>(null);
  const [localAcceptOpen, setLocalAcceptOpen] = useState(false);
  const [reason, setReason] = useState("");
  const [confirmRed, setConfirmRed] = useState(false);
  const [rejectOpen, setRejectOpen] = useState(false);
  const [decision, setDecision] = useState<string | null>(null);
  useEffect(() => {
    setResult(null);
    setQuote(null);
    setLocalAcceptOpen(false);
    setDecision(null);
  }, [regionId]);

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

  const run = useMutation({
    mutationFn: async (): Promise<RunResult> => {
      const t0 = performance.now();
      const portfolio = await api.postParetoPortfolio(regionId, {
        excluded_actions: excluded,
        allow_lighterage: allowed.lighterage,
        allow_winter_road: allowed.winter,
      });
      return { portfolio, wallMs: performance.now() - t0, goal, regionId, excluded, allowLighterage: allowed.lighterage, allowWinter: allowed.winter };
    },
    onSuccess: (r) => {
      setResult(r);
      setQuote(null);
      setLocalAcceptOpen(false);
      setDecision(null);
      ops.addJournal({
        kind: "run",
        regionId: r.regionId,
        title: "Запуск оптимизации (Pareto HiGHS LP)",
        detail: `Цель: ${GOALS.find((g) => g.id === r.goal)?.label}; исключено мер: ${r.excluded.length}; баржи ${r.allowLighterage ? "да" : "нет"}, зимники ${r.allowWinter ? "да" : "нет"}; ${Math.round(r.wallMs)} мс`,
      });
    },
  });

  const strategies = result?.portfolio.strategies ?? [];
  const goalSpec = GOALS.find((g) => g.id === (result?.goal ?? goal))!;
  const chosen: ParetoStrategy | null = strategies.find((s) => s.strategy_id === goalSpec.strategy) ?? null;
  const overBudget = chosen?.delta_cost_pct != null && chosen.delta_cost_pct > budgetPct;
  const inBudgetAlt =
    overBudget && strategies.length
      ? [...strategies].filter((s) => (s.delta_cost_pct ?? 0) <= budgetPct).sort((a, b2) => (b2.delta_cat1_timely_pre_freeze_pct ?? 0) - (a.delta_cat1_timely_pre_freeze_pct ?? 0))[0] ?? null
      : null;

  const targetNode =
    b?.forecast?.nodes.find((n) => n.node_id === optimizationTarget?.nodeId) ??
    [...(b?.forecast?.nodes ?? [])].sort((x, y) => y.disruption_probability - x.disruption_probability)[0] ??
    null;

  const before = useMemo(() => groupByTransport(b?.plan?.actions ?? [], b?.region), [b?.plan, b?.region]);
  const after = useMemo(() => (chosen?.actions ? groupByTransport(chosen.actions, b?.region) : null), [chosen, b?.region]);

  const quoteMut = useMutation({
    mutationFn: () =>
      api.postHitlQuote(regionId, {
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
    const localId = `loc-${newId().slice(0, 8)}`;
    setDecision(`Решение зафиксировано в локальном журнале (${localId}), автономный Shadow Mode — без записи во ФГИС.`);
    ops.addJournal({
      kind: "decision",
      regionId,
      title: `Рекомендация принята: ${goalSpec.label}`,
      detail: `Стратегия ${chosen.label_ru}; SLO 411-ФЗ ${sloStatusRu(chosen.slo_411fz_status)}${reason.trim() ? `; ${reason.trim()}` : ""}`,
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
        reason_text: `Цель: ${goalSpec.label}; стратегия ${chosen.strategy_id} (${chosen.label_ru}), SHA ${chosen.plan_sha256.slice(0, 12)}${reason.trim() ? `; ${reason.trim()}` : ""}`.slice(0, 500),
        confirm_red_override: red ? confirmRed : false,
      });
    },
    onSuccess: (res) => {
      void b.refetchJournal();
      setDecision(`Решение записано в журнал LATCH (${res.commit_id}), Shadow Mode — без записи во ФГИС.`);
      ops.addJournal({
        kind: "decision",
        regionId,
        title: `Рекомендация принята: ${goalSpec.label}`,
        detail: `Стратегия ${chosen?.label_ru}; коммит ${res.commit_id}; SLO 411-ФЗ ${sloStatusRu(res.slo_411fz_status)}`,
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
        <Card title="Параметры" sub="Горизонт планирования фиксирован: 14 суток" testId="opt-params">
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
            <button type="button" className="ui-btn ui-btn-primary" onClick={() => run.mutate()} disabled={run.isPending || !b?.region} data-testid="opt-run">
              <Play size={14} aria-hidden="true" /> {run.isPending ? "Расчёт…" : "Запустить расчёт"}
            </button>
            <span className="muted small tnum" role="status">
              {run.isPending
                ? "HiGHS LP решает портфель стратегий…"
                : result
                  ? `Готово: ${Math.round(result.wallMs)} мс (солвер ${fmtNum(result.portfolio.compute_ms, 1)} мс)`
                  : "Расчёт ещё не запускался"}
            </span>
          </div>
          {run.isError && <ErrorNote text={run.error instanceof Error ? run.error.message : "Ошибка расчёта"} onRetry={() => run.mutate()} />}
        </Card>

        <div className="stack">
          {!result ? (
            <Card title="Рекомендация" testId="opt-empty">
              <p className="muted">Выберите цель и меры, затем запустите расчёт. Сценарий рассчитывается HiGHS LP на 14-суточном прогнозе.</p>
            </Card>
          ) : !chosen ? (
            <ErrorNote text="Солвер не вернул стратегию для выбранной цели." />
          ) : (
            <>
              <Card
                title={`Рекомендация: ${goalSpec.label}`}
                sub={`Стратегия портфеля: ${chosen.label_ru}`}
                testId="opt-result"
                action={<span className={`slo slo-${chosen.slo_411fz_status}`}>SLO 411-ФЗ: {sloStatusRu(chosen.slo_411fz_status)}</span>}
              >
                <p>{chosen.hypothesis_ru}</p>
                <p className="muted">{chosen.tradeoff_ru}</p>
                <div className="kv-row tnum">
                  <span>Δ бюджета: <b>{fmtNum(chosen.delta_cost_mln_rub, 1)} млн ₽ ({fmtNum(chosen.delta_cost_pct ?? null, 1)}%)</b></span>
                  <span>Δ авиарейсов: <b>{fmtNum(chosen.delta_aviation_flights ?? null)}</b></span>
                  <span>Δ кат. 1 до ледостава: <b>{fmtNum(chosen.delta_cat1_timely_pre_freeze_pct ?? null, 1)} п.п.</b></span>
                  <ProvTag p={chosen.provenance ?? "MODEL"} />
                </div>
                {overBudget && (
                  <div className="warn-note" role="status" data-testid="opt-over-budget">
                    <ShieldAlert size={15} aria-hidden="true" /> Стратегия превышает допустимое увеличение бюджета ({budgetPct}%).
                    {inBudgetAlt ? ` В бюджете: «${inBudgetAlt.label_ru}» (+${fmtNum(inBudgetAlt.delta_cost_pct ?? 0, 1)}%).` : " Стратегий в бюджете нет."}
                  </div>
                )}
              </Card>

              <Card title="До / После" sub="Средняя загрузка рейса = 100 · т / (вместимость · рейсы); вместимость — из данных региона" testId="before-after">
                <div className="ba-grid">
                  <BAColumn title="До · действующий план системы" groups={before.groups} cargo={before.cargo} />
                  <BAColumn title={`После · ${chosen.label_ru}`} groups={after?.groups ?? []} cargo={after?.cargo ?? []} />
                </div>
              </Card>

              {targetNode && b.plan && b.forecast && (
                <Card title="Почему так: паспорт решения" sub={targetNode.node_name} testId="opt-passport">
                  <DecisionPassport411 node={targetNode} plan={{ ...b.plan, actions: chosen.actions ?? b.plan.actions }} forecast={b.forecast} />
                </Card>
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
                      <Check size={14} aria-hidden="true" /> {quoteMut.isPending ? "Котировка…" : "Принять"}
                    </button>
                    <button type="button" className="ui-btn" onClick={() => setRejectOpen((v) => !v)} aria-expanded={rejectOpen} data-testid="opt-reject">
                      <X size={14} aria-hidden="true" /> Отклонить
                    </button>
                  </div>
                ) : localAcceptOpen ? (
                  <div className="quote" data-testid="opt-quote">
                    <p>
                      Подтверждение решения (автономный Shadow Mode): Δ {fmtNum(chosen.delta_cost_mln_rub, 1)} млн ₽, авиарейсы{" "}
                      {fmtNum(chosen.delta_aviation_flights ?? 0)}, SLO 411-ФЗ <b>{sloStatusRu(chosen.slo_411fz_status)}</b>.
                    </p>
                    <p className="muted small">
                      Серверное хранилище LATCH (PostgreSQL) в локальном автономном режиме не подключено — решение фиксируется в локальном журнале браузера без записи во ФГИС.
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
                      Котировка LATCH: Δ {fmtNum(quote.delta_cost_mln_rub, 1)} млн ₽, авиарейсы {fmtNum(quote.delta_aviation_flights)}, SLO 411-ФЗ{" "}
                      <b>{sloStatusRu(quote.slo_411fz_status)}</b>, уровень <b>{quote.risk_tier === "red" ? "красный" : "зелёный"}</b>.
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
                  <ErrorNote text={((quoteMut.error ?? commitMut.error) as Error | null)?.message ?? "Ошибка LATCH"} />
                )}
              </Card>
            </>
          )}
        </div>
      </div>
      {optimizationTarget?.nodeId && targetNode && (
        <p className="muted small">Контекст: алерт по участку «{targetNode.node_name}».</p>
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
