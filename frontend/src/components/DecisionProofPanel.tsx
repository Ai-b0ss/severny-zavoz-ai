import { memo, useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  Fingerprint,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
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
import { humanizePlanText } from "../ops/labels";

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
  PARTIAL_LOAD: "Недогруз",
  REALLOCATE_VESSEL: "Переброска судна",
  WINTER_ROAD: "Автозимник",
  AVIATION_LAST_RESORT: "Авиамост",
  UNMET_DEMAND: "Недовоз",
  DEFERRED: "Отложено",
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

const ZERO_CELL_STYLE: React.CSSProperties = {
  padding: 0,
  borderBottom: "1px solid var(--hairline)",
};
const REASON_BADGE_STYLE: React.CSSProperties = { fontSize: 12.5 };
const DUAL_LABEL_STYLE: React.CSSProperties = {
  fontWeight: 500,
  color: "var(--text-primary)",
};
const DUAL_EXPLAIN_STYLE: React.CSSProperties = { marginTop: 2, fontSize: 12.5 };
const DUAL_PRICE_DANGER_STYLE: React.CSSProperties = {
  fontWeight: 600,
  color: "var(--status-danger)",
};
const DUAL_PRICE_ACCENT_STYLE: React.CSSProperties = {
  fontWeight: 600,
  color: "var(--accent-primary)",
};
const DUAL_TOGGLE_BTN_STYLE: React.CSSProperties = { marginTop: 8 };
const TABLE_TOP_GAP_STYLE: React.CSSProperties = { marginTop: 10 };
const TABLE_NO_GAP_STYLE: React.CSSProperties = { marginTop: 0 };
const SHOAL_EXPLAIN_STYLE: React.CSSProperties = { marginTop: 4 };
const CARD_CONTAIN_STYLE: React.CSSProperties = { contain: "layout style" };

function depthBasisPrefix(item: RejectedMeasure): string {
  if (item.reason_code === "EMPTY_RETURN_DRAFT_BLOCKED") return "возвр. ";
  if (item.reason_code === "STORM_SURGE_BLOCKED") return "сгон ";
  if (item.measure_type === "ACCELERATE_RIVER") return "паводк. ";
  return "прогн. ";
}

interface RejectedMeasureRowProps {
  item: RejectedMeasure;
  idx: number;
  isOpen: boolean;
  onToggle: (idx: number) => void;
}

const RejectedMeasureRow = memo(function RejectedMeasureRow({
  item,
  idx,
  isOpen,
  onToggle,
}: RejectedMeasureRowProps) {
  const hasDepthNums = item.available_depth_cm > 0 || item.required_depth_cm > 0;
  const drawerId = `proof-reason-${idx}`;
  const handleClick = useCallback(() => onToggle(idx), [onToggle, idx]);

  return (
    <tr className={`proof-row ${isOpen ? "expanded" : ""}`}>
      <td colSpan={4} style={ZERO_CELL_STYLE}>
        <button
          type="button"
          className="proof-row-btn"
          aria-expanded={isOpen}
          aria-controls={drawerId}
          onClick={handleClick}
          title="Нажмите или используйте Enter/Space для физического обоснования"
        >
          <span className="proof-node">{cleanNodeShort(item.node_name)}</span>
          <span>{MEASURE_LABEL_SHORT[item.measure_type] ?? item.measure_type}</span>
          <span>
            <span className="badge badge-danger" style={REASON_BADGE_STYLE}>
              {REASON_CODE_RU[item.reason_code] ?? item.reason_code}
            </span>
          </span>
          <span className="mono tabular-nums num-col proof-depth-cell">
            {hasDepthNums
              ? `${depthBasisPrefix(item)}${item.available_depth_cm} < ${item.required_depth_cm} см`
              : "—"}
            {isOpen ? (
              <ChevronUp size={13} aria-hidden="true" />
            ) : (
              <ChevronDown size={13} aria-hidden="true" />
            )}
          </span>
        </button>
        {isOpen && (
          <div id={drawerId} className="proof-reason-drawer">
            <div className="row-between">
              <span className="mono proof-code">{item.reason_code}</span>
              <span className={`badge badge-${item.provenance} mono tabular-nums`}>
                {item.provenance}
              </span>
            </div>
            <span>{item.reason_ru}</span>
          </div>
        )}
      </td>
    </tr>
  );
});

RejectedMeasureRow.displayName = "RejectedMeasureRow";

export const DecisionProofPanel = memo(function DecisionProofPanel({
  plan,
  provenance = null,
  forecast = null,
}: DecisionProofPanelProps) {
  const [expandedRejected, setExpandedRejected] = useState<number | null>(0);
  const [showAllDuals, setShowAllDuals] = useState<boolean>(false);

  const bundleSha =
    provenance?.model_bundle_sha256 ??
    forecast?.model_bundle_sha256 ??
    null;
  const boundaries = useMemo(
    () =>
      (provenance?.applicability_boundaries_ru && provenance.applicability_boundaries_ru.length > 0
        ? provenance.applicability_boundaries_ru
        : forecast?.applicability_boundaries_ru && forecast.applicability_boundaries_ru.length > 0
          ? forecast.applicability_boundaries_ru
          : DEFAULT_APPLICABILITY_BOUNDARIES_RU
      ).slice(0, 4),
    [provenance, forecast],
  );

  // Keep expanded row in bounds when region or rejected list changes
  const rejectedCount = plan.rejected_measures?.length ?? 0;
  useEffect(() => {
    setExpandedRejected((prev) => {
      if (rejectedCount === 0) return null;
      if (prev == null) return null;
      return prev >= rejectedCount ? 0 : prev;
    });
  }, [plan.region_id, rejectedCount]);

  const summary = useMemo(() => {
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
    const shoalDual =
      (plan.shadow_prices ?? []).find((sp) => sp.category === "shoal_draft_bottleneck") ?? null;
    const otherDuals = allDuals
      .filter((sp) => sp.category !== "shoal_draft_bottleneck")
      .sort((a, b) => {
        const pa = SHADOW_CATEGORY_PRIORITY[a.category] ?? 9;
        const pb = SHADOW_CATEGORY_PRIORITY[b.category] ?? 9;
        if (pa !== pb) return pa - pb;
        return Math.abs(b.shadow_price_rub_per_unit) - Math.abs(a.shadow_price_rub_per_unit);
      });

    return {
      diag,
      rob,
      backend,
      status,
      groundings,
      massErr,
      mipGapPct,
      mandateOk,
      mandateWarnings,
      rejected,
      shoalDual,
      otherDuals,
      hasShadowPricesArray: Array.isArray(plan.shadow_prices),
    };
  }, [plan]);

  const visibleDuals = useMemo(
    () => (showAllDuals ? summary.otherDuals : summary.otherDuals.slice(0, 4)),
    [showAllDuals, summary.otherDuals]
  );

  const handleToggleRejected = useCallback((idx: number) => {
    setExpandedRejected((prev) => (prev === idx ? null : idx));
  }, []);

  const handleToggleShowAllDuals = useCallback(() => {
    setShowAllDuals((v) => !v);
  }, []);

  const {
    diag,
    rob,
    backend,
    status,
    groundings,
    massErr,
    mipGapPct,
    mandateOk,
    mandateWarnings,
    rejected,
    shoalDual,
    otherDuals,
  } = summary;

  return (
    <div className="decision-proof-stack" data-testid="decision-proof-panel">
      {plan.explain_basis === "decision_point_plan" && (
        <div className="card-sub" data-testid="explain-basis-note">
          Объяснения (контрфактуалы, устойчивость тарифов, теневые цены) посчитаны для разового плана на{" "}
          {plan.explain_as_of_date ?? "дату решения"}
          {plan.explain_base_cost_mln_rub != null
            ? ` стоимостью ${plan.explain_base_cost_mln_rub.toLocaleString("ru-RU", { maximumFractionDigits: 1 })} млн ₽`
            : ""}
          , а не для итога ежедневной ретроспективы.
        </div>
      )}
      {/* 1. Solver Integrity & Relative ±20% Robustness Hairline Strip */}
      <div
        className="solver-integrity-strip tabular-nums"
        data-testid="solver-integrity-strip"
      >
        <span className="integrity-group" aria-label="Решатель">
        <span className="integrity-chip strong">
          <ShieldCheck size={13} aria-hidden="true" />
          {backend === "scipy_highs_milp" ? "HiGHS MILP" : "Фолбэк-солвер"}
        </span>
        <span className={`integrity-chip ${status === "OPTIMAL" ? "ok" : "warn"} mono tabular-nums`}>
          {status}
        </span>
        <span className="integrity-chip quiet mono tabular-nums">gap {fmt2(mipGapPct)}%</span>
        {diag && diag.milp_variables_count > 0 && (
          <span className="integrity-chip quiet mono tabular-nums">
            {diag.milp_variables_count} пер. ({diag.milp_integer_variables_count} цел.)
          </span>
        )}
        </span>
        <span className="integrity-group" aria-label="Безопасность плана">
        <span
          className={`integrity-chip ${groundings === 0 ? "ok" : "danger"} mono tabular-nums`}
        >
          {groundings} посадок (p50 / p05 возвр.)
        </span>
        <span className={`integrity-chip ${mandateOk ? "ok" : "danger"}`}>
          {mandateOk ? (
            <Check size={12} aria-hidden="true" />
          ) : (
            <AlertTriangle size={12} aria-hidden="true" />
          )}
          MandateGuard {mandateOk ? "✓" : "нарушен"}
        </span>
        {mandateWarnings.length > 0 && (
          <span
            className="integrity-chip warn mono tabular-nums"
            title={mandateWarnings.join("; ")}
          >
            <AlertTriangle size={12} aria-hidden="true" /> Срок авиа &gt; зазора (
            {mandateWarnings.length})
          </span>
        )}
        <span className="integrity-chip quiet mono tabular-nums">Δбаланс {fmt(massErr)} т</span>
        </span>
        <span className="integrity-group" aria-label="Устойчивость">
        {rob && (
          <span
            className={`integrity-chip ${rob.status === "ROBUST" ? "ok" : "warn"} mono tabular-nums`}
            title={rob.summary_ru}
          >
            Относ. ±{Math.round(rob.tariff_shift_pct)}%: {rob.status}
            {rob.changed_scenarios && rob.changed_scenarios.length > 0
              ? ` (${rob.changed_scenarios.length} сдв.)`
              : ""}
          </span>
        )}
        <span className={`badge badge-${diag?.provenance ?? "MODEL"} mono tabular-nums`}>
          {diag?.provenance ?? "MODEL"}
        </span>
        </span>
      </div>

      {/* 2. "Why this plan, not cheaper" — Accessible Rejected Cheaper Measures Proof Table */}
      <div
        className="card proof-card proof-rejected"
        data-testid="rejected-measures-block"
        style={CARD_CONTAIN_STYLE}
      >
        <div className="card-head">
          <div>
            <h3 className="card-title">Почему этот план, а не дешевле</h3>
            <div className="card-sub">
              Физическая проверка осадки, УКЦ +15 см и порожнего возврата (p05 conformal)
            </div>
          </div>
          <span
            className={`badge ${rejected.length > 0 ? "badge-danger" : "badge-success"} mono tabular-nums`}
          >
            {rejected.length > 0 ? `Заблокировано: ${rejected.length}` : "Блокировок нет"}
          </span>
        </div>

        {rejected.length === 0 ? (
          <div className="state-empty">
            <div className="state-title">Речные меры прошли проверку осадки</div>
            <div className="state-desc">
              При текущих параметрах падения воды и шторма все более дешёвые варианты безопасны по осадке и порожнему возврату.
            </div>
          </div>
        ) : (
          <div
            className="table-wrap"
            tabIndex={0}
            role="region"
            aria-label="Отклонённые более дешёвые меры и причины блокировки"
          >
            <table className="data-table proof-table">
              <thead>
                <tr>
                  <th scope="col">Узел</th>
                  <th scope="col">Отклонённая мера</th>
                  <th scope="col">Причина</th>
                  <th scope="col" className="num-col">
                    Глубина / Осадка
                  </th>
                </tr>
              </thead>
              <tbody>
                {rejected.map((item, idx) => (
                  <RejectedMeasureRow
                    key={`${item.node_id}-${item.measure_type}-${item.reason_code}-${idx}`}
                    item={item}
                    idx={idx}
                    isOpen={expandedRejected === idx}
                    onToggle={handleToggleRejected}
                  />
                ))}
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
        <div
          className="card proof-card"
          data-testid="shadow-prices-block"
          style={CARD_CONTAIN_STYLE}
        >
          <div className="card-head">
            <div>
              <h3 className="card-title">
                <SlidersHorizontal size={14} aria-hidden="true" /> Теневые цены узких мест (HiGHS
                LP Duals)
              </h3>
              <div className="card-sub">
                Предельный экономический эффект ослабления активных ограничений на 1 ед.
              </div>
            </div>
            <span className="badge badge-MODEL mono tabular-nums">MODEL</span>
          </div>

          {shoalDual && (
            <div className="shoal-dual-callout" data-testid="shoal-shadow-price">
              <div className="row-between">
                <span className="shoal-dual-title">{shoalDual.label_ru}</span>
                <strong className="mono tabular-nums shoal-dual-value">
                  {fmtShadowPrice(shoalDual.shadow_price_rub_per_unit, shoalDual.unit)}
                </strong>
              </div>
              <div className="meta-line" style={SHOAL_EXPLAIN_STYLE}>
                {humanizePlanText(shoalDual.explanation_ru)}
              </div>
            </div>
          )}

          {visibleDuals.length > 0 && (
            <>
              <div
                className="table-wrap"
                tabIndex={0}
                role="region"
                aria-label="Активные ограничения MILP и теневые цены"
                style={shoalDual ? TABLE_TOP_GAP_STYLE : TABLE_NO_GAP_STYLE}
              >
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Активное ограничение MILP</th>
                      <th scope="col" className="num-col">
                        Теневая цена
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleDuals.map((sp) => (
                      <tr key={sp.constraint_id} title={sp.explanation_ru}>
                        <td>
                          <div style={DUAL_LABEL_STYLE}>{sp.label_ru}</div>
                          <div className="meta-line" style={DUAL_EXPLAIN_STYLE}>
                            {humanizePlanText(sp.explanation_ru)}
                          </div>
                        </td>
                        <td
                          className="mono tabular-nums num-col"
                          style={
                            sp.category === "dead_gap_411fz"
                              ? DUAL_PRICE_DANGER_STYLE
                              : DUAL_PRICE_ACCENT_STYLE
                          }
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
                  style={DUAL_TOGGLE_BTN_STYLE}
                  aria-expanded={showAllDuals}
                  onClick={handleToggleShowAllDuals}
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
            style={{ fontSize: 12 }}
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
});

DecisionProofPanel.displayName = "DecisionProofPanel";
