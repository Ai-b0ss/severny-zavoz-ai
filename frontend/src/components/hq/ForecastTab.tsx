import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { idempotencyKey, opsApi, runJob } from "../../api/ops";
import { CheckCircle2, ChevronDown, Cpu, HelpCircle, RefreshCw } from "lucide-react";
import type { ForecastNode, RegionForecast } from "../../api/client";
import { useOps } from "../../ops/context";
import { dayMonthRu, freezeMethodRu } from "../../ops/labels";
import {
  RIVERS,
  addDays,
  diffDays,
  fmtNum,
  inRange,
  nodeStateAt,
  PERIOD_SPANS,
  parseIso,
  riskFromLevel,
  toIso,
  type RiverKey,
} from "../../ops/model";
import { dailyBand } from "../../utils/horizon";
import { PassabilityMatrix } from "../PassabilityMatrix";
import { BorderBeam } from "../fx/Effects";
import { RiskBadge } from "../geo/GeoOverlay";
import { ForecastChart, Legend, SwatchBox, SwatchLine, type ForecastChartData } from "./Charts";
import { Card, ErrorNote, HqHeader, Skeleton } from "./ui";

const DAY = 86_400_000;
/** Fact context shown before the run date: enough to read the trend, the 14-day outlook stays large. */
const FACT_WINDOW_DAYS = 40;
const QUANTILE_HELP =
  "Базовый прогноз — медиана модели (p50). Нижняя граница коридора — осторожная оценка (p05): глубина окажется ниже лишь в 5% случаев.";

/* ------------------------------------------------------------ freeze-up mini scale */

function FreezeUpCard({ forecast, asOf }: { forecast: RegionForecast; asOf: string | null }) {
  const f = forecast.freeze_up_forecast;
  if (!f) return null;
  const pts = [
    { key: "p10", cap: "Ранний", iso: f.p10 },
    { key: "p50", cap: "Ожидаемый", iso: f.p50 },
    { key: "p90", cap: "Поздний", iso: f.p90 },
  ].filter((p): p is { key: string; cap: string; iso: string } => Boolean(p.iso));
  if (!pts.length) return null;
  const t0 = parseIso(pts[0].iso);
  const t1 = parseIso(pts[pts.length - 1].iso);
  const pos = (iso: string) => (t1 > t0 ? ((parseIso(iso) - t0) / (t1 - t0)) * 100 : 50);
  const daysTo = asOf && f.p50 ? diffDays(asOf, f.p50) : null;
  return (
    <Card
      title="Прогноз ледостава"
      sub={freezeMethodRu(f.proxy)}
      testId="freeze-up-card"
    >
      <div className="ice-scale" role="img" aria-label={pts.map((p) => `${p.cap}: ${dayMonthRu(p.iso)}`).join(", ")}>
        <div className="ice-track" aria-hidden="true">
          <span className="ice-range" />
          {pts.map((p) => (
            <span key={p.key} className={`ice-dot ice-${p.key}`} style={{ left: `${pos(p.iso)}%` }} title={`${p.cap} ледостав: ${dayMonthRu(p.iso)} (${p.key})`} />
          ))}
        </div>
        <div className="ice-labels">
          {pts.map((p) => (
            <span key={p.key} className={`ice-label ice-${p.key}`} style={{ left: `${pos(p.iso)}%` }}>
              <small>{p.cap}</small>
              <b className="tnum">{dayMonthRu(p.iso)}</b>
            </span>
          ))}
        </div>
      </div>
      {daysTo != null && daysTo > 0 && (
        <p className="ice-note">
          Ожидаемый ледостав через <b className="tnum">{daysTo}</b> сут после даты расчёта — к этому сроку груз должен быть у потребителя.
        </p>
      )}
    </Card>
  );
}

/* ------------------------------------------------------------ route to the node */

function RouteCard({ node }: { node: ForecastNode }) {
  const route = node.route ?? [];
  if (!route.length) return null;
  return (
    <Card title="Маршрут к узлу" sub="Перекаты по пути и последний замер глубины на каждом" testId="route-card">
      <ol className="route-list">
        {route.map((seg) => {
          const a = seg.anchor;
          const isFact = Boolean(a?.source && a.source.startsWith("FACT"));
          return (
            <li key={seg.segment_id} className="route-item">
              <span className="route-day tnum" title="Сутки пути от отправления">
                {seg.transit_offset_days} сут
              </span>
              <div className="route-body">
                <strong>{seg.name_ru}</strong>
                {a ? (
                  <span className="route-anchor">
                    {isFact ? "Замер" : "Расчётная глубина"} {dayMonthRu(a.date)}: <b className="tnum">{Math.round(a.depth_cm)} см</b>
                    {a.method === "bulletin_carried" && a.age_days != null ? ` · перенесён, ${a.age_days} сут` : ""}
                  </span>
                ) : (
                  <span className="route-anchor muted">Замера нет</span>
                )}
              </div>
              {a && isFact && (
                <span className="route-src is-fact">
                  <CheckCircle2 size={14} aria-hidden="true" /> Замер
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </Card>
  );
}

/* ------------------------------------------------------------ tab */

export function ForecastTab() {
  const ops = useOps();
  const { filter, setFilter, bundles, date, provenance } = ops;
  const riverKey: RiverKey = filter === "all" ? "yana" : filter;
  const river = RIVERS.find((r) => r.key === riverKey)!;
  const b = bundles[river.regionId];
  const nodes = useMemo(() => (b?.forecast?.nodes ?? []).filter((n) => n.river === river.river), [b?.forecast, river.river]);
  const [nodeId, setNodeId] = useState<string | null>(null);
  const node = nodes.find((n) => n.node_id === nodeId) ?? nodes[0] ?? null;
  const [refreshing, setRefreshing] = useState(false);
  const [refreshInfo, setRefreshInfo] = useState<string | null>(null);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [retrainNote, setRetrainNote] = useState(false);
  const [techOpen, setTechOpen] = useState(false);
  const sc = b?.scrubber;
  const asOf = sc?.as_of_date ?? b?.forecast?.as_of_date ?? null;
  const horizonDayForDate = date && asOf && inRange(date, asOf, addDays(asOf, 14)) ? diffDays(asOf, date) : 0;
  const [day, setDay] = useState(horizonDayForDate);
  useEffect(() => setDay(horizonDayForDate), [horizonDayForDate]);
  useEffect(() => setNodeId(null), [riverKey]);
  // Opened from a node card on the map: focus that node once, after the river reset above
  const { focusNodeId, setFocusNodeId } = ops;
  useEffect(() => {
    if (focusNodeId && nodes.some((n) => n.node_id === focusNodeId)) {
      setNodeId(focusNodeId);
      setFocusNodeId(null);
    }
  }, [focusNodeId, nodes, setFocusNodeId]);

  const chart = useMemo<ForecastChartData | null>(() => {
    if (!node || !sc) return null;
    const mid = (from: string, to: string) => (parseIso(from) + parseIso(to)) / 2;
    const allFact = node.timeline
      .filter((t) => PERIOD_SPANS[t.period] && Number.isFinite(t.depth_cm))
      .map((t) => ({ x: mid(PERIOD_SPANS[t.period][0], PERIOD_SPANS[t.period][1]), y: t.depth_cm }))
      .sort((a, z) => a.x - z.x);
    const from = asOf ? parseIso(asOf) - FACT_WINDOW_DAYS * DAY : -Infinity;
    const recent = allFact.filter((p) => p.x >= from);
    const fact = recent.length >= 2 ? recent : allFact.slice(-2);
    const p50: { x: number; y: number }[] = [];
    const band: { x: number; lo: number; hi: number }[] = [];
    if (asOf) {
      for (let d = 0; d <= (sc.horizon_days ?? 14); d++) {
        const v = dailyBand(node, d);
        const x = parseIso(asOf) + d * DAY;
        p50.push({ x, y: v.p50 });
        band.push({ x, lo: v.p05, hi: v.p50 });
      }
    }
    return {
      fact,
      p50,
      band,
      asOfX: asOf ? parseIso(asOf) : null,
      threshold: node.required_loaded_draft_cm,
      lighterThreshold: node.lighterage_draft_cm,
    };
  }, [node, sc, asOf]);

  const fc = b?.forecast;
  const metrics = fc?.metrics;
  const test = metrics?.test_2026 ?? null;
  const state = node && date ? nodeStateAt(node, sc, date) : null;

  /** Only the metrics the model actually reports: an empty row is never shown. */
  const metricRows = useMemo(() => {
    const pick = (...v: Array<number | null | undefined>) => v.find((x) => x != null && Number.isFinite(x)) ?? null;
    const glofasCov = metrics?.coverage_by_quantile?.glofas_test_2026;
    const glofasP10P90 =
      glofasCov && Number.isFinite(glofasCov["0.9"]) && Number.isFinite(glofasCov["0.1"])
        ? glofasCov["0.9"] - glofasCov["0.1"]
        : null;
    const covP10P90 = pick(test?.coverage_p10_p90, metrics?.coverage_p10_p90, glofasP10P90);
    const covLabel =
      glofasP10P90 != null && test?.coverage_p10_p90 == null && metrics?.coverage_p10_p90 == null
        ? "Покрытие интервала p10–p90 (GloFAS)"
        : "Покрытие интервала p10–p90";
    const rows: Array<{ label: string; value: number | null; fmt: (v: number) => string; hint?: string }> = [
      { label: "Средняя ошибка глубины (MAE), тест 2026", value: pick(test?.mae_depth_cm, metrics?.mae_depth_cm), fmt: (v) => `${fmtNum(v, 1)} см` },
      { label: "Ошибка наивного прогноза «как вчера»", value: pick(test?.naive_persistence_mae_depth_cm_overall), fmt: (v) => `${fmtNum(v, 1)} см`, hint: "MAE модели-ориентира persistence на тех же днях" },
      { label: "RMSE глубины", value: pick(test?.rmse_depth_cm, metrics?.rmse_depth_cm), fmt: (v) => `${fmtNum(v, 1)} см` },
      { label: "Точность сигнала срыва (ROC-AUC)", value: pick(test?.roc_auc_disruption, metrics?.roc_auc_disruption), fmt: (v) => fmtNum(v, 3) },
      { label: "PR-AUC сигнала срыва", value: pick(test?.pr_auc_disruption, metrics?.pr_auc_disruption), fmt: (v) => fmtNum(v, 3) },
      { label: "Калибровка вероятностей (Brier)", value: pick(test?.brier_score, metrics?.brier_score), fmt: (v) => fmtNum(v, 3), hint: "Чем ближе к 0, тем лучше" },
      { label: covLabel, value: covP10P90, fmt: (v) => `${fmtNum(v * 100, 1)}%` },
      { label: "NSE глубины", value: pick(test?.nse_depth, metrics?.nse_depth), fmt: (v) => fmtNum(v, 3) },
      { label: "Опасный пропуск (тест 2026)", value: pick(metrics?.dangerous_miss_rate), fmt: (v) => `${fmtNum(v * 100, 1)}%` },
    ];
    return rows.filter((r) => r.value != null);
  }, [test, metrics]);

  // HQ server: the model registry tells whether retraining is available on this stand
  const modelsQuery = useQuery({ queryKey: ["ops-models"], queryFn: () => opsApi.models(), enabled: ops.server.ready, retry: false, staleTime: 60_000 });
  const registry = modelsQuery.data ?? null;
  const [training, setTraining] = useState<string | null>(null);

  const refresh = async () => {
    setRefreshing(true);
    setRefreshError(null);
    const t0 = performance.now();
    try {
      const issue = date ?? asOf;
      if (ops.server.ready && issue) {
        // A real inference job on the server: new forecast + alerts, then the views re-read
        await runJob({ kind: "forecast_inference", region_id: river.regionId, as_of_date: issue, parameters: { force_refresh: true }, idempotency_key: idempotencyKey("fc") });
        ops.server.refresh();
      }
      await b.refetchForecast();
      const secs = (performance.now() - t0) / 1000;
      setRefreshInfo(`Прогноз пересчитан за ${secs < 1 ? `${Math.round(secs * 1000)} мс` : `${fmtNum(secs, 1)} с`} · ${new Date().toLocaleTimeString("ru-RU")}`);
      if (!ops.server.ready) ops.addJournal({ kind: "run", regionId: river.regionId, title: "Обновление прогноза глубины", detail: `Пересчёт прогноза на 14 суток для бассейна ${b.region?.short_name ?? river.regionId}` });
    } catch (e) {
      setRefreshError(e instanceof Error ? e.message : "Ошибка запроса прогноза");
    } finally {
      setRefreshing(false);
    }
  };

  const retrain = async () => {
    setRetrainNote(true);
    if (!ops.server.ready || !registry?.training.available) return;
    setTraining("Обучение запущено…");
    try {
      const job = await runJob({ kind: "model_training", parameters: { profile: "fast" }, idempotency_key: idempotencyKey("train") }, (j) =>
        setTraining(j.status === "running" ? "Идёт обучение модели…" : "Обучение в очереди…")
      );
      setTraining(`Обучение завершено: ${job.result_ref?.id ?? "новая версия"} опубликована`);
      void modelsQuery.refetch();
      ops.server.refresh();
    } catch (e) {
      setTraining(e instanceof Error ? `Обучение не удалось: ${e.message}` : "Обучение не удалось");
    }
  };

  const sha = (provenance?.model_bundle_sha256 ?? fc?.model_bundle_sha256 ?? null)?.slice(0, 16) ?? null;

  return (
    <div className="hq-page" data-testid="tab-forecast">
      <HqHeader title="ML-прогнозы" />
      <div className="toolbar-row">
        <div className="ui-seg" role="group" aria-label="Река">
          {RIVERS.map((r) => (
            <button key={r.key} type="button" className={`ui-seg-btn ${riverKey === r.key ? "is-active" : ""}`} aria-pressed={riverKey === r.key} onClick={() => setFilter(r.key)}>
              {r.label}
            </button>
          ))}
        </div>
        <label className="ui-field">
          <span>Гидропост / участок</span>
          <select className="ui-select" value={node?.node_id ?? ""} onChange={(e) => setNodeId(e.target.value)} data-testid="forecast-node-select">
            {nodes.map((n) => (
              <option key={n.node_id} value={n.node_id}>
                {n.node_name}
              </option>
            ))}
          </select>
        </label>
      </div>

      {!fc ? (
        b?.error ? <ErrorNote text={b.error} onRetry={() => void b.refetchForecast()} /> : <Skeleton h={320} />
      ) : !node ? (
        <ErrorNote text="Для выбранной реки нет участков в прогнозе." />
      ) : (
        <>
          <Card
            title={`Глубина на перекате: ${node.limiting_shoal}`}
            sub={`Прогноз глубины на 14 суток от ${dayMonthRu(asOf)}`}
            testId="forecast-card"
            className="beam-host"
            action={
              <div className="card-actions">
                {state && <RiskBadge status={state.status} label={`${dayMonthRu(date)}: ${state.status === "unknown" ? "нет данных" : `${state.depthCm} см`}`} />}
                <RiskBadge status={riskFromLevel(node.risk_level)} label={`Риск срыва: ${Math.round(node.disruption_probability * 100)}%`} />
              </div>
            }
          >
            <BorderBeam active={refreshing} />
            <div className="fc-legend-row">
              <Legend
                items={[
                  { label: "Факт замеров", swatch: <SwatchLine color="var(--ui-text)" /> },
                  { label: "Базовый прогноз", swatch: <SwatchLine color="var(--viz-plan)" /> },
                  { label: "Осторожный коридор риска", swatch: <SwatchBox color="color-mix(in srgb, var(--viz-plan) 28%, transparent)" /> },
                  { label: `Судно с грузом (${node.required_loaded_draft_cm} см)`, swatch: <SwatchLine dashed color="var(--viz-ship)" /> },
                  { label: `Мелкосидящая баржа (${node.lighterage_draft_cm} см)`, swatch: <SwatchLine dashed color="var(--viz-barge)" /> },
                ]}
              />
              <span className="help-dot" title={QUANTILE_HELP} aria-label={QUANTILE_HELP} role="img">
                <HelpCircle size={15} aria-hidden="true" />
              </span>
            </div>
            {chart && <ForecastChart data={chart} xFormat={(x) => dayMonthRu(toIso(x))} />}
          </Card>

          <div className="grid-2-1 fc-row">
            <Card title="Матрица проходимости судов" sub="Профили флота по дням прогноза · нажмите на день, чтобы выбрать дату" testId="passability-card">
              <PassabilityMatrix
                node={node}
                risk={b.plan?.risk_profile?.find((r) => r.node_id === node.node_id) ?? null}
                asOf={asOf}
                day={day}
                shiftCm={0}
                onDayChange={(d) => {
                  setDay(d);
                  if (asOf) ops.setDate(addDays(asOf, d));
                }}
              />
            </Card>
            <div className="stack">
              <FreezeUpCard forecast={fc} asOf={asOf} />
              <RouteCard node={node} />
            </div>
          </div>

          <section className={`ui-card hq-card tech-acc ${techOpen ? "is-open" : ""}`} data-testid="model-quality">
            <button
              type="button"
              className="tech-acc-head"
              aria-expanded={techOpen}
              aria-controls="tech-acc-body"
              onClick={() => setTechOpen((v) => !v)}
              data-testid="forecast-tech-toggle"
            >
              <span>
                <strong>Технические метрики модели и воспроизводимость</strong>
                <small>Качество на тесте 2026, версия модели, источники данных, обновление и переобучение</small>
              </span>
              <ChevronDown size={18} className="tech-acc-chev" aria-hidden="true" />
            </button>
            {techOpen && (
              <div className="tech-acc-body" id="tech-acc-body">
                <div className="tech-grid">
                  <div>
                    <h4 className="tech-h">Качество модели</h4>
                    <dl className="metric-list">
                      {metricRows.map((r) => (
                        <div key={r.label} className="metric-row" title={r.hint}>
                          <dt>{r.label}</dt>
                          <dd className="tnum">{r.fmt(r.value!)}</dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                  <div>
                    <h4 className="tech-h">Воспроизводимость</h4>
                    <dl className="metric-list">
                      {metrics?.model_type && (
                        <div className="metric-row">
                          <dt>Тип модели</dt>
                          <dd>{metrics.model_type}</dd>
                        </div>
                      )}
                      {(registry?.active_version ?? fc.model_version) && (
                        <div className="metric-row">
                          <dt>Версия модели</dt>
                          <dd className="mono small">{registry?.active_version ?? fc.model_version}</dd>
                        </div>
                      )}
                      {(fc.issued_at ?? fc.as_of_date) && (
                        <div className="metric-row">
                          <dt>Выпуск прогноза</dt>
                          <dd className="tnum">{dayMonthRu(fc.issued_at ?? fc.as_of_date)} 2026</dd>
                        </div>
                      )}
                      {sha && (
                        <div className="metric-row">
                          <dt>Контрольная сумма модели (SHA-256)</dt>
                          <dd className="mono small">{sha}</dd>
                        </div>
                      )}
                      {b.forecastUpdatedAt > 0 && (
                        <div className="metric-row">
                          <dt>Последнее обновление</dt>
                          <dd className="tnum">{new Date(b.forecastUpdatedAt).toLocaleString("ru-RU")}</dd>
                        </div>
                      )}
                    </dl>
                    {metrics?.data_sources?.length ? (
                      <>
                        <h4 className="tech-h">Источники данных</h4>
                        <ul className="tech-sources">
                          {metrics.data_sources.map((src) => (
                            <li key={src}>{src}</li>
                          ))}
                        </ul>
                      </>
                    ) : null}
                  </div>
                </div>
                <div className="btn-row">
                  <button type="button" className="ui-btn ui-btn-primary" onClick={() => void refresh()} disabled={refreshing} data-testid="forecast-refresh">
                    <RefreshCw size={14} aria-hidden="true" className={refreshing ? "spin" : ""} />
                    {refreshing ? "Обновление…" : "Обновить прогноз"}
                  </button>
                  <button type="button" className="ui-btn" onClick={() => void retrain()} aria-expanded={retrainNote} data-testid="forecast-retrain">
                    <Cpu size={14} aria-hidden="true" /> Переобучить модель
                  </button>
                </div>
                {refreshInfo && !refreshError && <p className="muted small" role="status">{refreshInfo}</p>}
                {refreshError && <ErrorNote text={refreshError} />}
                {retrainNote && (
                  <div className="info-note" role="status" data-testid="retrain-status">
                    {training ??
                      (ops.server.ready
                        ? registry?.training.available
                          ? "Готово к запуску обучения"
                          : "Переобучение на этом стенде выключено: работает опубликованная версия модели. Новая версия появится после обучения на сервере штаба."
                        : "Сервер штаба недоступен: переобучение запускается только на сервере.")}
                  </div>
                )}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
