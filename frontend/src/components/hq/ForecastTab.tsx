import { useEffect, useMemo, useState } from "react";
import { Cpu, RefreshCw } from "lucide-react";
import { useOps } from "../../ops/context";
import {
  RIVERS,
  addDays,
  diffDays,
  fmtDate,
  fmtDateShort,
  fmtNum,
  fmtPct,
  hydropostStatusRu,
  inRange,
  nodeStateAt,
  PERIOD_SPANS,
  parseIso,
  riskFromLevel,
  toIso,
  type RiverKey,
} from "../../ops/model";
import { depthAt } from "../../utils/horizon";
import { PassabilityMatrix } from "../PassabilityMatrix";
import { ForecastV3Details } from "../ForecastV3Details";
import { BorderBeam } from "../fx/Effects";
import { RiskBadge } from "../geo/GeoOverlay";
import { ForecastChart, Legend, SwatchBox, SwatchLine, type ForecastChartData } from "./Charts";
import { Card, ErrorNote, HqHeader, ProvTag, Skeleton } from "./ui";

const DAY = 86_400_000;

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
  const sc = b?.scrubber;
  const asOf = sc?.as_of_date ?? b?.forecast?.as_of_date ?? null;
  const horizonDayForDate = date && asOf && inRange(date, asOf, addDays(asOf, 14)) ? diffDays(asOf, date) : 0;
  const [day, setDay] = useState(horizonDayForDate);
  useEffect(() => setDay(horizonDayForDate), [horizonDayForDate]);
  useEffect(() => setNodeId(null), [riverKey]);

  const chart = useMemo<ForecastChartData | null>(() => {
    if (!node || !sc) return null;
    const mid = (from: string, to: string) => (parseIso(from) + parseIso(to)) / 2;
    const fact = node.timeline
      .filter((t) => PERIOD_SPANS[t.period] && Number.isFinite(t.depth_cm))
      .map((t) => ({ x: mid(PERIOD_SPANS[t.period][0], PERIOD_SPANS[t.period][1]), y: t.depth_cm }));
    const p50: { x: number; y: number }[] = [];
    const band: { x: number; lo: number; hi: number }[] = [];
    if (asOf) {
      const days = node.days ?? [];
      for (let d = 0; d <= (sc.horizon_days ?? 14); d++) {
        // Real ML v3 daily quantiles where the API has them; the period interpolation only as fallback
        const real = days.find((x) => x.h === d);
        const v = real ? { p50: real.depth_p50_cm, p05: real.depth_p05_cm } : depthAt(node, d);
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

  const metrics = b?.forecast?.metrics;
  const test = metrics?.test_2026 ?? null;
  const state = node && date ? nodeStateAt(node, sc, date) : null;
  const maeDepth = test?.mae_depth_cm ?? metrics?.mae_depth_cm ?? null;
  const rmseDepth = test?.rmse_depth_cm ?? metrics?.rmse_depth_cm ?? null;
  const persistMae = test?.naive_persistence_mae_depth_cm_overall ?? null;
  const rocAuc = test?.roc_auc_disruption ?? metrics?.roc_auc_disruption ?? null;
  const prAuc = test?.pr_auc_disruption ?? metrics?.pr_auc_disruption ?? null;
  const brier = test?.brier_score ?? metrics?.brier_score ?? null;
  const glofasCov = metrics?.coverage_by_quantile?.glofas_test_2026;
  const glofasP10P90 =
    glofasCov && Number.isFinite(glofasCov["0.9"]) && Number.isFinite(glofasCov["0.1"])
      ? glofasCov["0.9"] - glofasCov["0.1"]
      : null;
  const covP10P90 = test?.coverage_p10_p90 ?? metrics?.coverage_p10_p90 ?? glofasP10P90;
  const nseDepth = test?.nse_depth ?? metrics?.nse_depth ?? null;
  const pinballP10 = test?.pinball_p10 ?? metrics?.pinball_p10 ?? null;
  const pinballP50 = test?.pinball_p50 ?? metrics?.pinball_p50 ?? null;
  const dangerMiss = metrics?.dangerous_miss_rate ?? null;
  const fmtUnit = (v: number | null | undefined, unit: string, digits = 2) =>
    v == null || !Number.isFinite(v) ? "н/д" : `${fmtNum(v, digits)} ${unit}`;

  const refresh = async () => {
    setRefreshing(true);
    setRefreshError(null);
    const t0 = performance.now();
    try {
      await b.refetchForecast();
      setRefreshInfo(`Ответ модели получен за ${Math.round(performance.now() - t0)} мс · ${new Date().toLocaleTimeString("ru-RU")}`);
      ops.addJournal({ kind: "run", regionId: river.regionId, title: "Обновление ML-прогноза", detail: `Пересчёт прогноза для бассейна ${b.region?.short_name ?? river.regionId}` });
    } catch (e) {
      setRefreshError(e instanceof Error ? e.message : "Ошибка запроса прогноза");
    } finally {
      setRefreshing(false);
    }
  };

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

      {!b?.forecast ? (
        b?.error ? <ErrorNote text={b.error} onRetry={() => void b.refetchForecast()} /> : <Skeleton h={320} />
      ) : !node ? (
        <ErrorNote text="Для выбранной реки нет участков в прогнозе." />
      ) : (
        <>
          <Card
            title={`Глубина на перекате: ${node.limiting_shoal}`}
            sub={`Дата расчёта ${fmtDate(asOf)} · горизонт ${sc?.horizon_days ?? 14} сут · ${hydropostStatusRu(node.hydropost_status)}`}
            testId="forecast-card"
            action={
              <div className="card-actions">
                {state && <RiskBadge status={state.status} label={`${fmtDate(date)}: ${state.status === "unknown" ? "н/д" : `${state.depthCm} см`}`} />}
                <RiskBadge status={riskFromLevel(node.risk_level)} label={`P срыва ${Math.round(node.disruption_probability * 100)}%`} />
              </div>
            }
          >
            <Legend
              items={[
                { label: "Факт (медиана периода)", swatch: <SwatchLine /> },
                { label: "Прогноз p50", swatch: <SwatchLine dashed /> },
                { label: "Интервал p05–p50", swatch: <SwatchBox color="rgba(63,63,70,0.16)" /> },
                { label: "Порог проходимости", swatch: <SwatchLine color="var(--risk-critical)" /> },
              ]}
            />
            {chart && <ForecastChart data={chart} xFormat={(x) => fmtDateShort(toIso(x))} />}
          </Card>

          <div className="grid-2-1">
            <Card title="Матрица проходимости судов" sub="Профили флота × сутки прогноза" testId="passability-card">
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
            <Card title="Качество модели" sub={metrics?.model_type} testId="model-quality" className="beam-host">
              <BorderBeam active={refreshing} />
              <dl className="metric-list">
                <dt>MAE глубины (тест 2026)</dt>
                <dd className="tnum">{fmtUnit(maeDepth, "см", 2)}</dd>
                {rmseDepth != null ? (
                  <>
                    <dt>RMSE глубины</dt>
                    <dd className="tnum">{fmtUnit(rmseDepth, "см", 2)}</dd>
                  </>
                ) : persistMae != null ? (
                  <>
                    <dt>Бейзлайн persistence</dt>
                    <dd className="tnum">{fmtUnit(persistMae, "см", 2)}</dd>
                  </>
                ) : null}
                <dt>ROC-AUC срыва</dt>
                <dd className="tnum">{fmtNum(rocAuc, 3)}</dd>
                {prAuc != null && (
                  <>
                    <dt>PR-AUC срыва</dt>
                    <dd className="tnum">{fmtNum(prAuc, 3)}</dd>
                  </>
                )}
                <dt>Brier score</dt>
                <dd className="tnum">{fmtNum(brier, 3)}</dd>
                {covP10P90 != null && (
                  <>
                    <dt>{glofasP10P90 != null && test?.coverage_p10_p90 == null && metrics?.coverage_p10_p90 == null ? "Покрытие p10–p90 (GloFAS)" : "Покрытие p10–p90"}</dt>
                    <dd className="tnum">{fmtPct(covP10P90 * 100, 1)}</dd>
                  </>
                )}
                {nseDepth != null ? (
                  <>
                    <dt>NSE глубины</dt>
                    <dd className="tnum">{fmtNum(nseDepth, 3)}</dd>
                  </>
                ) : pinballP10 != null && pinballP50 != null ? (
                  <>
                    <dt>Pinball p10 / p50</dt>
                    <dd className="tnum">{`${fmtNum(pinballP10, 2)} / ${fmtNum(pinballP50, 2)} см`}</dd>
                  </>
                ) : null}
                {dangerMiss != null && (
                  <>
                    <dt>Опасный пропуск (тест 2026)</dt>
                    <dd className="tnum">{fmtPct(dangerMiss * 100, 1)}</dd>
                  </>
                )}
                <dt>Модель (SHA-256)</dt>
                <dd className="mono small">{(provenance?.model_bundle_sha256 ?? b.forecast.model_bundle_sha256 ?? "н/д").slice(0, 16)}</dd>
                <dt>Последнее обновление</dt>
                <dd className="tnum">{b.forecastUpdatedAt ? new Date(b.forecastUpdatedAt).toLocaleString("ru-RU") : "н/д"}</dd>
              </dl>
              <div className="metric-prov">
                Метрики: <ProvTag p={metrics?.provenance} /> · {metrics?.data_sources?.slice(0, 2).join(", ")}
              </div>
              <div className="btn-row">
                <button type="button" className="ui-btn ui-btn-primary" onClick={() => void refresh()} disabled={refreshing} data-testid="forecast-refresh">
                  <RefreshCw size={14} aria-hidden="true" className={refreshing ? "spin" : ""} />
                  {refreshing ? "Инференс…" : "Обновить прогноз"}
                </button>
                <button type="button" className="ui-btn" onClick={() => setRetrainNote((v) => !v)} aria-expanded={retrainNote} data-testid="forecast-retrain">
                  <Cpu size={14} aria-hidden="true" /> Переобучить модель
                </button>
              </div>
              {refreshInfo && !refreshError && <p className="muted small" role="status">{refreshInfo}</p>}
              {refreshError && <ErrorNote text={refreshError} />}
              {retrainNote && (
                <div className="info-note" role="status" data-testid="retrain-status">
                  Переобучение недоступно из интерфейса: в офлайн-прототипе нет эндпоинта обучения. Модель обучается отдельным пайплайном
                  <code> make train</code> (<code>python -m ml.train</code>, walk-forward с тестом на 2026) и подхватывается сервисом по новому SHA-256 бандла.
                </div>
              )}
            </Card>
          </div>

          <Card title="Детали ML v3" sub="Суточные квантили p01–p50 на 14 сут, прогноз ледостава и маршрут к узлу" testId="forecast-v3-details">
            <ForecastV3Details forecast={b.forecast} node={node} />
          </Card>
        </>
      )}
    </div>
  );
}
