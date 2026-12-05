import { useState } from "react";
import { AlertTriangle, Check, ChevronDown, ChevronUp, Fingerprint, ShieldAlert, ShieldCheck, SlidersHorizontal } from "lucide-react";
import {
  cleanNodeShort,
  fmt,
  fmt2,
  fmtShadowPrice,
  type MeasureType,
  type ProvenanceResponse,
  type RegionForecast,
  type RejectedMeasure,
  type ReroutePlan,
  type ShadowPriceItem,
} from "../api/client";

export const DEFAULT_APPLICABILITY_BOUNDARIES_RU: string[] = [
  "Не заменяет официальные лоцманские промеры и ст. 77 КВВТ РФ — расчёт опирается на прогнозные уровни (p50/p05) и ДЗЗ.",
  "Не моделирует суточную микродинамику штормового сгона без локальных АМС и судовых датчиков в контуре.",
  "Тарифы флота, лихтеровки, автозимника и штраф недопоставки 2-й кат. имеют статус ASSUMPTION до синхронизации с договорами ЛОРП/ЕРП.",
  "Работает исключительно в Shadow Mode (fgis_write_back = false, pdn_152fz_processed = false): решение утверждает штаб 411-ФЗ.",
];

interface DecisionProofPanelProps {
  plan: ReroutePlan;
  provenance?: ProvenanceResponse | null;
  forecast?: RegionForecast | null;
}

const MEASURE_LABEL_SHORT: Record<MeasureType, string> = {
  ACCELERATE_RIVER: "Стандартный флот",
  LIGHTERAGE: "Лихтеровка / паузка",
  REALLOCATE_VESSEL: "Переброска судна",
  WINTER_ROAD: "Автозимник",
  AVIATION_LAST_RESORT: "Авиамост",
  UNMET_DEMAND: "Недовоз",
};

const REASON_CODE_RU: Record<RejectedMeasure["reason_code"], string> = {
  LOADED_DRAFT_BLOCKED: "Осадка в грузу",
  EMPTY_RETURN_DRAFT_BLOCKED: "Порожний возврат",
  STORM_SURGE_BLOCKED: "Штормовой сгон",
  DISABLED_BY_REQUEST: "Отключено в сценарии",
  CAPACITY_EXHAUSTED: "Лимит флота",
};

const SHADOW_CATEGORY_PRIORITY: Record<ShadowPriceItem["category"], number> = {
  shoal_draft_bottleneck: 0,
  dead_gap_411fz: 1,
  fleet_capacity: 2,
  expedite_window: 3,
  node_cat1_marginal: 4,
};

function depthBasisPrefix(item: RejectedMeasure): string {
  if (item.reason_code === "EMPTY_RETURN_DRAFT_BLOCKED") return "возвр. ";
  if (item.reason_code === "STORM_SURGE_BLOCKED") return "сгон ";
  if (item.measure_type === "ACCELERATE_RIVER") return "паводк. ";
  return "прогн. ";
}

export function DecisionProofPanel({
  plan,
  provenance = null,
  forecast = null,
}: DecisionProofPanelProps) {
  const [expandedRejected, setExpandedRejected] = useState<number | null>(0);
  const [showAllDuals, setShowAllDuals] = useState(false);

  const bundleSha =
    provenance?.model_bundle_sha256 ??
    forecast?.model_bundle_sha256 ??
    null;
  const boundaries =
    (provenance?.applicability_boundaries_ru && provenance.applicability_boundaries_ru.length > 0
      ? provenance.applicability_boundaries_ru
      : forecast?.applicability_boundaries_ru && forecast.applicability_boundaries_ru.length > 0
        ? forecast.applicability_boundaries_ru
        : DEFAULT_APPLICABILITY_BOUNDARIES_RU
    ).slice(0, 4);

  const diag = plan.solver_diagnostics;
  const rob = plan.robustness ?? null;
  const backend = diag?.backend ?? plan.solver_backend ?? "scipy_highs_milp";
  const status = diag?.status ?? plan.solver_status ?? "OPTIMAL";
  const groundings = diag?.groundings_count ?? plan.summary.groundings_count ?? 0;
  const massErr = diag?.mass_balance_error_tons ?? 0;
  const mipGapPct = (diag?.mip_gap ?? 0) * 100;
  const mandateOk = diag ? diag.mandate_guard_passed : true;
  const mandateWarnings = diag?.mandate_guard_warnings ?? [];

  const rejected = plan.rejected_measures ?? [];
  const allDuals = (plan.shadow_prices ?? []).filter((sp) => sp.is_binding);
  const shoalDual = allDuals.find((sp) => sp.category === "shoal_draft_bottleneck") ?? null;
  const otherDuals = allDuals
    .filter((sp) => sp.category !== "shoal_draft_bottleneck")
    .sort((a, b) => {
      const pa = SHADOW_CATEGORY_PRIORITY[a.category] ?? 9;
      const pb = SHADOW_CATEGORY_PRIORITY[b.category] ?? 9;
      if (pa !== pb) return pa - pb;
      return Math.abs(b.shadow_price_rub_per_unit) - Math.abs(a.shadow_price_rub_per_unit);
    });
  const visibleDuals = showAllDuals ? otherDuals : otherDuals.slice(0, 4);

  return (
    <div className="decision-proof-stack" data-testid="decision-proof-panel">
      {/* 1. Solver Integrity & Relative ±20% Robustness Hairline Strip */}
      <div className="solver-integrity-strip" data-testid="solver-integrity-strip">
        <span className="integrity-chip strong">
          <ShieldCheck size={13} />
          {backend === "scipy_highs_milp" ? "HiGHS MILP" : "Фолбэк-солвер"}
        </span>
        <span className={`integrity-chip ${status === "OPTIMAL" ? "ok" : "warn"} mono`}>
          {status}
        </span>
        <span className="integrity-chip mono">MIP Gap {fmt2(mipGapPct)}%</span>
        {diag && diag.milp_variables_count > 0 && (
          <span className="integrity-chip mono">
            Переменных: {diag.milp_variables_count} ({diag.milp_integer_variables_count} цел.)
          </span>
        )}
        <span className={`integrity-chip ${groundings === 0 ? "ok" : "danger"} mono`}>
          {groundings} посадок (p50 / p05 возвр.)
        </span>
        <span className="integrity-chip mono">Баланс Δ={fmt(massErr)} т</span>
        <span className={`integrity-chip ${mandateOk ? "ok" : "danger"}`}>
          {mandateOk ? <Check size={12} /> : <AlertTriangle size={12} />}
          MandateGuard {mandateOk ? "✓" : "нарушен"}
        </span>
        {mandateWarnings.length > 0 && (
          <span className="integrity-chip warn mono" title={mandateWarnings.join("; ")}>
            <AlertTriangle size={12} /> Срок авиа &gt; зазора ({mandateWarnings.length})
          </span>
        )}
        {rob && (
          <span
            className={`integrity-chip ${rob.status === "ROBUST" ? "ok" : "warn"} mono`}
            title={rob.summary_ru}
          >
            Относ. ±{Math.round(rob.tariff_shift_pct)}%: {rob.status}
            {rob.changed_scenarios && rob.changed_scenarios.length > 0
              ? ` (${rob.changed_scenarios.length} сдв.)`
              : ""}
          </span>
        )}
      </div>

      {/* 2. "Why this plan, not cheaper" — Accessible Rejected Cheaper Measures Proof Table */}
      <div className="card proof-card proof-rejected" data-testid="rejected-measures-block">
        <div className="card-head">
          <div>
            <h3 className="card-title">Почему этот план, а не дешевле</h3>
            <div className="card-sub">
              Отклонённые более дешёвые меры — физическая проверка осадки, УКЦ +15 см и порожнего возврата
            </div>
          </div>
          <span className={`badge ${rejected.length > 0 ? "badge-danger" : "badge-success"} mono`}>
            {rejected.length > 0 ? `Заблокировано: ${rejected.length}` : "Блокировок нет"}
          </span>
        </div>

        {rejected.length === 0 ? (
          <div className="meta-line" style={{ marginTop: 0 }}>
            При текущих параметрах падения воды и шторма все более дешёвые речные меры прошли проверку осадки и порожнего возврата.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table proof-table">
              <thead>
                <tr>
                  <th>Узел</th>
                  <th>Отклонённая мера</th>
                  <th>Причина</th>
                  <th className="num-col">Глубина / Осадка</th>
                </tr>
              </thead>
              <tbody>
                {rejected.map((item, idx) => {
                  const isOpen = expandedRejected === idx;
                  const hasDepthNums = item.available_depth_cm > 0 || item.required_depth_cm > 0;
                  const drawerId = `proof-reason-${idx}`;
                  return (
                    <tr
                      key={`${item.node_id}-${item.measure_type}-${item.reason_code}-${idx}`}
                      className={`proof-row ${isOpen ? "expanded" : ""}`}
                    >
                      <td colSpan={4} style={{ padding: 0, borderBottom: "1px solid var(--hairline)" }}>
                        <button
                          type="button"
                          className="proof-row-btn"
                          aria-expanded={isOpen}
                          aria-controls={drawerId}
                          onClick={() => setExpandedRejected(isOpen ? null : idx)}
                          title="Нажмите или используйте Enter/Space для физического обоснования"
                        >
                          <span className="proof-node">{cleanNodeShort(item.node_name)}</span>
                          <span>{MEASURE_LABEL_SHORT[item.measure_type] ?? item.measure_type}</span>
                          <span>
                            <span className="badge badge-danger" style={{ fontSize: 11 }}>
                              {REASON_CODE_RU[item.reason_code] ?? item.reason_code}
                            </span>
                          </span>
                          <span className="mono num-col proof-depth-cell">
                            {hasDepthNums
                              ? `${depthBasisPrefix(item)}${item.available_depth_cm} < ${item.required_depth_cm} см`
                              : "—"}
                            {isOpen ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                          </span>
                        </button>
                        {isOpen && (
                          <div id={drawerId} className="proof-reason-drawer">
                            <span className="mono proof-code">{item.reason_code}</span>
                            <span>{item.reason_ru}</span>
                          </div>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <div className="proof-rule-footer">
          Жёсткие физические ограничения осадки (гружёный ход p50 + ТПС, порожний возврат p05 conformal, УКЦ +15 см) и 411-ФЗ не ослабляются ради снижения стоимости.
        </div>
      </div>

      {/* 3. Shadow Prices of Bottlenecks (HiGHS LP Duals) */}
      {(shoalDual || otherDuals.length > 0) && (
        <div className="card proof-card" data-testid="shadow-prices-block">
          <div className="card-head">
            <div>
              <h3 className="card-title">
                <SlidersHorizontal size={14} /> Теневые цены узких мест (HiGHS LP Duals)
              </h3>
              <div className="card-sub">
                Предельный экономический эффект ослабления активных ограничений на 1 ед.
              </div>
            </div>
            <span className="badge badge-MODEL">MODEL</span>
          </div>

          {shoalDual && (
            <div className="shoal-dual-callout" data-testid="shoal-shadow-price">
              <div className="row-between">
                <span className="shoal-dual-title">{shoalDual.label_ru}</span>
                <strong className="mono shoal-dual-value">
                  {fmtShadowPrice(shoalDual.shadow_price_rub_per_unit, shoalDual.unit)}
                </strong>
              </div>
              <div className="meta-line" style={{ marginTop: 4 }}>
                {shoalDual.explanation_ru}
              </div>
            </div>
          )}

          {visibleDuals.length > 0 && (
            <>
              <div className="table-wrap" style={{ marginTop: shoalDual ? 10 : 0 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Активное ограничение MILP</th>
                      <th className="num-col">Теневая цена</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleDuals.map((sp) => (
                      <tr key={sp.constraint_id} title={sp.explanation_ru}>
                        <td>
                          <div style={{ fontWeight: 500, color: "var(--text-primary)" }}>{sp.label_ru}</div>
                          <div className="meta-line" style={{ marginTop: 2, fontSize: 11 }}>
                            {sp.explanation_ru}
                          </div>
                        </td>
                        <td
                          className="mono num-col"
                          style={{
                            fontWeight: 600,
                            color: sp.category === "dead_gap_411fz" ? "var(--status-danger)" : "var(--accent-primary)",
                          }}
                        >
                          {fmtShadowPrice(sp.shadow_price_rub_per_unit, sp.unit)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {otherDuals.length > 4 && (
                <button
                  type="button"
                  className="btn btn-xs"
                  style={{ marginTop: 8 }}
                  onClick={() => setShowAllDuals((v) => !v)}
                >
                  {showAllDuals
                    ? "Свернуть до топ-4"
                    : `Показать все активные ограничения (${otherDuals.length})`}
                </button>
              )}
            </>
          )}
        </div>
      )}

      {/* 4. Applicability Boundaries ("What the calculation does NOT prove") & Model Bundle SHA-256 */}
      <div className="card proof-card boundaries-card" data-testid="applicability-boundaries-card">
        <div className="card-head" style={{ marginBottom: 8 }}>
          <div>
            <h3 className="card-title">
              <ShieldAlert size={14} style={{ color: "var(--status-warning)" }} />
              Границы применимости (что расчёт НЕ доказывает)
            </h3>
            <div className="card-sub">
              Честная карточка ограничений модели и криптографическая фиксация артефактов
            </div>
          </div>
          <span
            className="badge badge-quiet mono"
            data-testid="model-bundle-sha256"
            title={bundleSha ? `SHA-256 hydro_forecast_bundle.joblib: ${bundleSha}` : "Проверка хэша модельного бандла"}
            style={{ fontSize: 10.5 }}
          >
            <Fingerprint size={11} />
            {bundleSha ? `SHA-256: ${bundleSha.slice(0, 12)}` : "SHA-256: offline-bundle"}
          </span>
        </div>
        <ul className="boundaries-list">
          {boundaries.map((line, idx) => (
            <li key={`bound-${idx}`}>{line}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
