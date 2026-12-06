import { FileCheck2, Fingerprint, Lock, Printer, ShieldAlert, ShieldCheck } from "lucide-react";
import {
  cleanNodeShort,
  type Compare2026Response,
  type ExportContractResponse,
  fmt,
  fmtShadowPrice,
  fmtSigned,
  type HealthResponse,
  type ProvenanceResponse,
  type RegionForecast,
  type RerouteAction,
  type ReroutePlan,
  type RerouteRequest,
  scenarioLabelForRegion,
  SEASON_LABEL_RU,
  type SeasonFilter,
} from "../api/client";
import {
  DISPOSITION_LABEL_RU,
  LATCH_REASON_LABEL_MAP,
  makeActionDispositionKeys,
  summarizeDispositions,
  useDispositions,
  useLatchJournal,
} from "../utils/dispositions";
import { DEFAULT_APPLICABILITY_BOUNDARIES_RU } from "./DecisionProofPanel";
import { humanizePlanText } from "../ops/labels";

interface DispatchPassportProps {
  regionId: string;
  regionName: string;
  request: RerouteRequest;
  seasonFilter?: SeasonFilter;
  contract: ExportContractResponse;
  health: HealthResponse | null;
  plan: ReroutePlan | null;
  compare: Compare2026Response | null;
  forecast: RegionForecast | null;
  provenance?: ProvenanceResponse | null;
  onPrint: () => void;
}

const MAX_PRINT_ACTIONS = 12;

export function DispatchPassport({
  regionId,
  regionName,
  request,
  seasonFilter = "all",
  contract,
  health,
  plan,
  compare,
  forecast,
  provenance = null,
  onPrint,
}: DispatchPassportProps) {
  const { dispositions } = useDispositions();
  const { entries: latchEntries } = useLatchJournal(regionId);
  const contractFullActions = Array.isArray(contract.output_payload?.recommended_actions)
    ? (contract.output_payload.recommended_actions as RerouteAction[])
    : null;
  const actions: RerouteAction[] =
    seasonFilter !== "all" && contractFullActions && contractFullActions.length > 0
      ? contractFullActions
      : (plan?.actions ?? []);
  const actionDispKeys = makeActionDispositionKeys(regionId, actions);
  const summary = plan?.summary ?? null;
  const fm = plan?.fleet_metrics ?? null;
  const diag = plan?.solver_diagnostics ?? null;
  const rejected = plan?.rejected_measures ?? [];
  const shoalDual =
    (plan?.shadow_prices ?? []).find((sp) => sp.category === "shoal_draft_bottleneck") ?? null;
  const dispSummary = summarizeDispositions(regionId, actions, dispositions);

  const shaShort = health?.precomputed_sha256
    ? health.precomputed_sha256.slice(0, 12)
    : "live-session";

  const modelBundleSha =
    provenance?.model_bundle_sha256 ??
    health?.model_bundle_sha256 ??
    forecast?.model_bundle_sha256 ??
    null;

  const applicabilityBoundaries = (
    provenance?.applicability_boundaries_ru && provenance.applicability_boundaries_ru.length > 0
      ? provenance.applicability_boundaries_ru
      : health?.applicability_boundaries_ru && health.applicability_boundaries_ru.length > 0
        ? health.applicability_boundaries_ru
        : forecast?.applicability_boundaries_ru && forecast.applicability_boundaries_ru.length > 0
          ? forecast.applicability_boundaries_ru
          : DEFAULT_APPLICABILITY_BOUNDARIES_RU
  ).slice(0, 4);

  // Live dynamic saving computed against status-quo 2026 (or as-was fallback)
  const baseCompareCost =
    compare?.status_quo_2026?.total_cost_mln_rub ??
    compare?.as_was_2026.estimated_total_cost_mln_rub ??
    null;
  const regionalSaving =
    baseCompareCost != null && summary
      ? Number((baseCompareCost - summary.total_cost_mln_rub).toFixed(1))
      : null;

  const sentinelAvailable =
    forecast?.sentinel_available === true ||
    compare?.sentinel_available === true ||
    Boolean(forecast?.nodes.some((n) => n.hydropost_status?.includes("SENTINEL")));

  const scenarioTitle = scenarioLabelForRegion(
    request.scenario,
    sentinelAvailable,
    plan?.scenario_label_ru
  );

  const sb = contract.security_boundaries;
  const fgisWriteBack = sb ? sb.fgis_write_back : false;
  const pdn152 = sb ? sb.pdn_152fz_processed : false;
  const fgisWriteStr = String(fgisWriteBack).toUpperCase();
  const pdnStr = pdn152 ? "1" : "0";
  const hiddenActionsCount = Math.max(0, actions.length - MAX_PRINT_ACTIONS);

  return (
    <div className="passport-wrapper" data-testid="dispatch-passport">
      {/* On-screen compact executive preview card */}
      <div className="card passport-preview-card">
        <div className="card-head">
          <div>
            <h3 className="card-title">
              <FileCheck2 size={15} /> Паспорт штабного решения 411-ФЗ (А4)
            </h3>
            <div className="card-sub">
              Аудируемая сводка для штаба региона и перевозчика · SHA-256{" "}
              <span className="mono">{shaShort}</span>
            </div>
          </div>
          <button
            type="button"
            className="btn btn-xs"
            onClick={onPrint}
            disabled={!plan}
            title={!plan ? "Дождитесь завершения расчёта MILP" : "Открыть печатную форму А4"}
            data-testid="passport-print-btn-inline"
          >
            <Printer size={12} /> Печать / PDF
          </button>
        </div>

        {!plan ? (
          <div className="meta-line" data-testid="passport-unavailable">
            Данные расчёта недоступны. Дождитесь ответа солвера MILP или нажмите «Пересчитать» на вкладке 411-ФЗ.
          </div>
        ) : (
          <>
            <div className="passport-mini-wallets">
              <div className="passport-wallet">
                <div className="passport-wallet-kicker">Кошелёк 1 · Перевозчик ({fm?.carrier_name ?? "флот"})</div>
                <div className="passport-wallet-val mono ok">
                  {fm ? `${fmtSigned(fm.demurrage_saving_mln_rub)} млн ₽` : "—"}
                </div>
                <div className="meta-line">
                  {fm ? `${fmt(fm.saved_vessel_days)} судо-сут · загрузка ${fm.fleet_load_factor_pct}%` : "Простой флота"}
                </div>
              </div>
              <div className="passport-wallet">
                <div className="passport-wallet-kicker">Кошелёк 2 · Региональный бюджет</div>
                <div className="passport-wallet-val mono" data-testid="passport-live-cost">
                  {summary ? `${fmt(summary.total_cost_mln_rub)} млн ₽` : "—"}
                </div>
                <div className="meta-line">
                  {regionalSaving != null && (
                    <>
                      Экономия vs 2026:{" "}
                      <span className="mono" data-testid="passport-live-saving">
                        {fmtSigned(regionalSaving)} млн ₽
                      </span>
                      {" · "}
                    </>
                  )}
                  {summary?.cat1_timely_pre_freeze_pct != null
                    ? `Кат.1 до льда ${fmt(summary.cat1_timely_pre_freeze_pct)}% / всего ${fmt(summary.cat1_completion_pct)}%`
                    : summary
                      ? `Кат.1: ${fmt(summary.cat1_completion_pct)}%`
                      : "—"}
                </div>
              </div>
            </div>

            <div className="passport-attestation mono">
              <span>
                <ShieldCheck size={12} /> fgis_write_back={fgisWriteStr}
              </span>
              <span>pdn_152fz={pdnStr}</span>
              <span>
                HITL: Принято {dispSummary.accepted} / Изм. {dispSummary.modified} / Откл. {dispSummary.rejected}
              </span>
              {seasonFilter !== "all" && (
                <span data-testid="passport-season-scope">
                  Паспорт: полный сезон (фильтр карты: {SEASON_LABEL_RU[seasonFilter]})
                </span>
              )}
              {shoalDual && (
                <span>
                  Перекат: {fmtShadowPrice(shoalDual.shadow_price_rub_per_unit, shoalDual.unit)}
                </span>
              )}
              {modelBundleSha && (
                <span data-testid="passport-model-sha" title={`Model Bundle SHA-256: ${modelBundleSha}`}>
                  <Fingerprint size={11} /> Model SHA: {modelBundleSha.slice(0, 12)}
                </span>
              )}
              {latchEntries.length > 0 && (
                <span data-testid="passport-latch-count">
                  <Lock size={11} /> LATCH SHA-256: {latchEntries.length}
                </span>
              )}
            </div>

            {latchEntries.length > 0 && (
              <div className="passport-latch-preview" data-testid="passport-latch-journal">
                <div className="passport-sub-kicker">
                  <Lock size={11} /> Журнал спорных рейсов (LATCH SHA-256)
                </div>
                {latchEntries.slice(0, 3).map((e, i) => (
                  <div key={e.commit_id ?? `${e.quote_id}-${i}`} className="passport-latch-line mono">
                    <span>SHA:{e.plan_sha256.slice(0, 12)} · {e.risk_tier.toUpperCase()} · SLO {e.slo_411fz_status}</span>
                    <span>Δ {fmtSigned(e.delta_cost_mln_rub)} млн ₽ / {fmtSigned(e.delta_aviation_flights)} р.</span>
                  </div>
                ))}
              </div>
            )}

            <div className="passport-boundaries-preview" data-testid="passport-boundaries-card">
              <div className="passport-sub-kicker">
                <ShieldAlert size={11} /> Границы применимости (что расчёт НЕ доказывает)
              </div>
              <ul className="boundaries-list compact">
                {applicabilityBoundaries.map((b, i) => (
                  <li key={`pb-${i}`}>{b}</li>
                ))}
              </ul>
            </div>
          </>
        )}
      </div>

      {/* Full Printable A4 Audit Sheet (isolated cleanly by @media print) */}
      <section className="dispatch-passport-sheet" aria-label="Печатная форма паспорта решения 411-ФЗ">
        <header className="passport-a4-head">
          <div>
            <div className="passport-a4-kicker mono">
              ПАСПОРТ ШТАБНОГО РЕШЕНИЯ 411-ФЗ · CONTRACT v{contract.contract_version} · SHA-256:{shaShort}
            </div>
            <h1 className="passport-a4-title">{regionName}</h1>
            <div className="passport-a4-sub">
              Сценарий: <strong>{scenarioTitle}</strong>
              {seasonFilter !== "all" && (
                <> · Охват: <strong>полный сезон</strong> (фильтр карты: {SEASON_LABEL_RU[seasonFilter]})</>
              )}{" "}
              · Сформировано:{" "}
              <span className="mono">{contract.generated_at_utc}</span>
            </div>
          </div>
          <div className="passport-a4-stamp mono">
            <div>РЕЖИМ ПАРАЛЛЕЛЬНОГО РАСЧЁТА</div>
            <div>СОВЕТЧИК ДИСПЕТЧЕРА / SHADOW MODE</div>
            <div>
              fgis_write_back = {fgisWriteStr} · ПДн 152-ФЗ = {pdnStr}
            </div>
          </div>
        </header>

        {!plan ? (
          <div className="passport-a4-section">
            <h2 className="passport-a4-h2">Данные расчёта недоступны</h2>
            <p>Актуальный расчёт солвера MILP отсутствует; печать неподтверждённого плана заблокирована.</p>
          </div>
        ) : (
          <>
            {/* Two-Wallet Executive Strip */}
            <div className="passport-a4-wallets">
              <div className="passport-a4-box">
                <div className="passport-a4-box-title">КОШЕЛЁК 1 · ПЕРЕВОЗЧИК ({fm?.carrier_name ?? "ЛОРП / ЕРП"})</div>
                <div className="passport-a4-big mono">
                  {fm ? `${fmtSigned(fm.demurrage_saving_mln_rub)} млн ₽` : "—"}
                </div>
                <div>
                  Сохранённые судо-сутки: <strong className="mono">{fm ? fmt(fm.saved_vessel_days) : "—"}</strong> ·
                  Загрузка флота: <strong className="mono">{fm ? `${fm.fleet_load_factor_pct}%` : "—"}</strong>
                </div>
              </div>

              <div className="passport-a4-box">
                <div className="passport-a4-box-title">КОШЕЛЁК 2 · РЕГИОНАЛЬНЫЙ БЮДЖЕТ (411-ФЗ)</div>
                <div className="passport-a4-big mono">
                  {summary ? `${fmt(summary.total_cost_mln_rub)} млн ₽` : "—"}
                  {regionalSaving != null ? ` (экономия ${fmtSigned(regionalSaving)} млн ₽)` : ""}
                </div>
                <div>
                  1-я кат. до ледостава:{" "}
                  <strong className="mono">
                    {summary?.cat1_timely_pre_freeze_pct != null ? `${fmt(summary.cat1_timely_pre_freeze_pct)}%` : "—"}
                  </strong>{" "}
                  · Всего с зимником: <strong className="mono">{summary ? `${fmt(summary.cat1_completion_pct)}%` : "—"}</strong> ·
                  Авиамост: <strong className="mono">{summary ? `${summary.aviation_flights_count} р. (${fmt(summary.aviation_tons)} т)` : "—"}</strong>
                </div>
              </div>
            </div>

            {/* Solver Integrity + Binding Shadow Price + Rejected Cheaper Measures */}
            <div className="passport-a4-section">
              <h2 className="passport-a4-h2">1. Верификация солвера HiGHS MILP и узких мест</h2>
              <div className="passport-a4-meta mono">
                Солвер: {diag?.backend === "scipy_highs_milp" ? "HiGHS MILP" : (diag?.backend ?? plan.solver_backend ?? "—")} ·
                Статус: {diag?.status ?? plan.solver_status ?? "—"} ·
                Посадок на мель: {diag?.groundings_count ?? summary?.groundings_count ?? "—"} ·
                Баланс массы Δ={diag ? `${fmt(diag.mass_balance_error_tons)} т` : "—"} ·
                MandateGuard: {diag ? (diag.mandate_guard_passed ? "PASS" : "FAIL") : "—"}
              </div>
              {shoalDual && (
                <div className="passport-a4-callout">
                  <strong>Теневая цена лимитирующего переката:</strong> {shoalDual.label_ru} ={" "}
                  <strong className="mono">{fmtShadowPrice(shoalDual.shadow_price_rub_per_unit, shoalDual.unit)}</strong>.{" "}
                  {humanizePlanText(shoalDual.explanation_ru)}
                </div>
              )}
              {rejected.length > 0 && (
                <div className="passport-a4-rejected">
                  <strong>Отклонённые более дешёвые меры (жёсткий запрет посадки на мель):</strong>
                  <ul>
                    {rejected.map((r, i) => (
                      <li key={`${r.node_id}-${i}`}>
                        <strong className="mono">[{r.reason_code}]</strong> {cleanNodeShort(r.node_name)} — {r.reason_ru}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            {/* Top MILP Actions + HITL Dispositions */}
            <div className="passport-a4-section">
              <h2 className="passport-a4-h2">
                2. Рекомендованные меры и журнал диспетчера (Принято: {dispSummary.accepted} · Изменено:{" "}
                {dispSummary.modified} · Отклонено: {dispSummary.rejected} · Ожидает: {dispSummary.pending})
              </h2>
              <table className="passport-a4-table">
                <thead>
                  <tr>
                    <th>Узел</th>
                    <th>Мера (411-ФЗ)</th>
                    <th>Кат.</th>
                    <th className="num-col">Тонны</th>
                    <th className="num-col">Млн ₽</th>
                    <th>Осадка / Возврат</th>
                    <th>Статус HITL</th>
                  </tr>
                </thead>
                <tbody>
                  {actions.slice(0, MAX_PRINT_ACTIONS).map((a, idx) => {
                    const key = actionDispKeys[idx];
                    const st = dispositions[key]?.status ?? "PENDING";
                    return (
                      <tr key={key}>
                        <td>{cleanNodeShort(a.node_name)}</td>
                        <td>{a.measure_label_ru}</td>
                        <td className="mono">Кат.{a.cargo_category}</td>
                        <td className="mono num-col">{fmt(a.tons)}</td>
                        <td className="mono num-col">{fmt(a.cost_mln_rub)}</td>
                        <td className="mono">
                          {(a.required_draft_cm ?? 0) > 0
                            ? `${a.physical_depth_cm}≥${a.required_draft_cm} см`
                            : "Суша/Авиа"}
                          {(a.required_empty_draft_cm ?? 0) > 0 && (a.return_depth_cm ?? 0) > 0
                            ? ` · возвр.${a.return_depth_cm}≥${a.required_empty_draft_cm}`
                            : ""}
                        </td>
                        <td className="mono">{DISPOSITION_LABEL_RU[st]}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {hiddenActionsCount > 0 && (
                <div className="passport-a4-meta" style={{ marginTop: 6 }}>
                  … и ещё {hiddenActionsCount} мер (полный список в CSV-выгрузке).
                </div>
              )}
            </div>

            {/* Section 3: Disputed Trips Journal (LATCH SHA-256) */}
            {latchEntries.length > 0 && (
              <div className="passport-a4-section">
                <h2 className="passport-a4-h2">
                  3. Журнал спорных рейсов и ручных вмешательств (LATCH SHA-256)
                </h2>
                <table className="passport-a4-table">
                  <thead>
                    <tr>
                      <th>План SHA-256</th>
                      <th>Шлюз / SLO</th>
                      <th className="num-col">Δ бюджет</th>
                      <th className="num-col">Δ авиа</th>
                      <th>Причина диспетчера</th>
                    </tr>
                  </thead>
                  <tbody>
                    {latchEntries.slice(0, 8).map((entry, idx) => (
                      <tr key={entry.commit_id ?? `${entry.quote_id}-${idx}`}>
                        <td className="mono">{entry.plan_sha256.slice(0, 14)}</td>
                        <td className="mono">{entry.risk_tier.toUpperCase()} / {entry.slo_411fz_status}</td>
                        <td className="mono num-col">{fmtSigned(entry.delta_cost_mln_rub)} млн ₽</td>
                        <td className="mono num-col">{fmtSigned(entry.delta_aviation_flights)} р.</td>
                        <td>
                          {LATCH_REASON_LABEL_MAP[entry.reason_code ?? ""] ?? entry.reason_code ?? "—"}
                          {entry.reason_text && entry.reason_text !== LATCH_REASON_LABEL_MAP[entry.reason_code ?? ""]
                            ? ` (${entry.reason_text})`
                            : ""}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Section 4: Applicability Boundaries ("What the calculation does NOT prove") + Model Bundle SHA-256 */}
            <div className="passport-a4-section">
              <h2 className="passport-a4-h2">
                {latchEntries.length > 0 ? "4." : "3."} Границы применимости (что расчёт НЕ доказывает)
              </h2>
              <div className="passport-a4-meta mono">
                Model Bundle SHA-256: {modelBundleSha ?? "offline-bundle"} · Precomputed SHA-256: {shaShort}
              </div>
              <div className="passport-a4-rejected">
                <ul>
                  {applicabilityBoundaries.map((b, i) => (
                    <li key={`a4b-${i}`}>{b}</li>
                  ))}
                </ul>
              </div>
            </div>
          </>
        )}

        {/* ML Validation & Provenance Legend */}
        <footer className="passport-a4-footer">
          <div>
            <strong>Прогнозный контур:</strong>{" "}
            {forecast
              ? `Регион Holdout 2026: MAE ${forecast.metrics.mae_depth_cm != null ? `${fmt(forecast.metrics.mae_depth_cm)} см` : "—"}, ROC-AUC ${forecast.metrics.roc_auc_disruption != null ? forecast.metrics.roc_auc_disruption.toFixed(3) : "—"}; ледостав ${forecast.freeze_up_date}, зимник ${forecast.winter_road_open_date} (мёртвый зазор ${forecast.dead_gap_days} сут, FACT_2026).`
              : "Данные прогноза синхронизированы."}
          </div>
          <div className="mono" style={{ marginTop: 4 }}>
            Легенда происхождения: FACT_2026 (фактические данные 2026) · FACT_SENTINEL2_STAC / FACT_SENTINEL1_SAR (спутниковый ДЗЗ) · MODEL (walk-forward ML / HiGHS MILP) · ASSUMPTION (тарифные и нормо-допущения).
          </div>
        </footer>
      </section>
    </div>
  );
}
