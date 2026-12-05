import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Check,
  Copy,
  Download,
  ExternalLink,
  Printer,
  X,
} from "lucide-react";
import {
  api,
  type Compare2026Response,
  type ContractValidationResponse,
  type ExportContractResponse,
  type ProvenanceResponse,
  type RegionForecast,
  type ReroutePlan,
  type RerouteRequest,
  type SeasonFilter,
} from "../api/client";
import { DispatchPassport } from "./DispatchPassport";

interface ContractPanelProps {
  regionId: string;
  regionName: string;
  request: RerouteRequest;
  seasonFilter: SeasonFilter;
  contract: ExportContractResponse;
  plan: ReroutePlan | null;
  compare: Compare2026Response | null;
  forecast: RegionForecast | null;
  provenance?: ProvenanceResponse | null;
}

function sanitizeKpiText(text: string): string {
  return text.replace(/(≥\s*)?(?:7|14)\s*[–—-]\s*\d+\s*сут/gi, "≤ 14 сут");
}

function sanitizeContractForDisplay(raw: ExportContractResponse): ExportContractResponse {
  if (!Array.isArray(raw.shadow_mode_roadmap)) return raw;
  return {
    ...raw,
    shadow_mode_roadmap: raw.shadow_mode_roadmap.map((st) => ({
      ...st,
      kpi: typeof st.kpi === "string" ? sanitizeKpiText(st.kpi) : st.kpi,
    })),
  };
}

export function ContractPanel({
  regionId,
  regionName,
  request,
  seasonFilter,
  contract,
  plan,
  compare,
  forecast,
  provenance = null,
}: ContractPanelProps) {
  const displayContract = useMemo(() => sanitizeContractForDisplay(contract), [contract]);
  const [editorText, setEditorText] = useState("");
  const [validation, setValidation] = useState<ContractValidationResponse | null>(null);
  const [syntaxErr, setSyntaxErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: () => api.health(),
    staleTime: 60_000,
    retry: false,
  });

  const runValidation = async (raw: string) => {
    setSyntaxErr(null);
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch (e) {
      setValidation(null);
      setSyntaxErr(e instanceof Error ? e.message : "Ошибка синтаксиса JSON");
      return;
    }
    const res = await api.validateContract(parsed);
    setValidation(res);
  };

  useEffect(() => {
    const pretty = JSON.stringify(displayContract, null, 2);
    setEditorText(pretty);
    void runValidation(pretty);
  }, [displayContract]);

  const handlePrintPassport = () => {
    if (!plan) return;
    const cleanup = () => {
      delete document.documentElement.dataset.print;
      window.removeEventListener("afterprint", cleanup);
    };
    document.documentElement.dataset.print = "dispatch-passport";
    window.addEventListener("afterprint", cleanup);
    window.print();
    setTimeout(cleanup, 2500);
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(editorText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* ignore */
    }
  };

  const handleDownloadJson = () => {
    const blob = new Blob([editorText], { type: "application/json;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `severny_zavoz_contract_${regionId}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const handleLoadBroken = () => {
    const broken = structuredClone(displayContract) as unknown as Record<string, unknown>;
    broken.fgis_modification_required = true;
    broken.deployment_mode = "DIRECT_FGIS_WRITE";
    const op = broken.output_payload as Record<string, unknown> | undefined;
    if (op?.recommended_summary && typeof op.recommended_summary === "object") {
      const sm = op.recommended_summary as Record<string, unknown>;
      sm.cat1_completion_pct = 82.0;
      sm.provenance = "UNVERIFIED_LLM";
    }
    const raw = JSON.stringify(broken, null, 2);
    setEditorText(raw);
    void runValidation(raw);
  };

  return (
    <>
      {/* Exports & Printable Dispatch Passport */}
      <div className="card">
        <div className="card-head">
          <div>
            <h3 className="card-title">Выгрузка для штаба и API</h3>
            <div className="card-sub">
              Режим параллельного расчёта (советчик диспетчера / Shadow Mode)
            </div>
          </div>
          <span className="badge badge-quiet mono">v{contract.contract_version}</span>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={handlePrintPassport}
            disabled={!plan}
            title={!plan ? "Дождитесь завершения расчёта MILP" : "Печать / PDF паспорта решения"}
            data-testid="print-dispatch-passport-btn"
          >
            <Printer size={13} /> Паспорт решения (Печать / PDF)
          </button>
          <a className="btn" href={api.exportCsvUrl(regionId, request, seasonFilter)}>
            <Download size={13} /> Штабной CSV (Excel)
          </a>
          <button type="button" className="btn" onClick={handleDownloadJson}>
            <Download size={13} /> JSON
          </button>
          <button type="button" className="btn" onClick={handleCopy}>
            <Copy size={13} /> {copied ? "Скопировано" : "Копировать"}
          </button>
          <a className="btn" href="/openapi.json" target="_blank" rel="noopener noreferrer">
            <ExternalLink size={13} /> OpenAPI 3.1
          </a>
        </div>
      </div>

      {/* Killer Feature #4: One-Click Printable A4 Dispatch Passport */}
      <DispatchPassport
        regionId={regionId}
        regionName={regionName}
        request={request}
        seasonFilter={seasonFilter}
        contract={displayContract}
        health={healthQuery.data ?? null}
        plan={plan}
        compare={compare}
        forecast={forecast}
        provenance={provenance}
        onPrint={handlePrintPassport}
      />

      {/* Shadow Mode Pilot Table (Russian framing) */}
      <div className="card">
        <div className="card-head">
          <div>
            <h3 className="card-title">План пилота: режим параллельного расчёта (советчик диспетчера / Shadow Mode)</h3>
            <div className="card-sub">
              Внешняя оболочка, органично дополняющая ФГИС: 0 ПДн (152-ФЗ), fgis_write_back = FALSE, без ФСТЭК № 17 на пилоте
            </div>
          </div>
        </div>
        <div className="table-wrap" tabIndex={0} role="region" aria-label="Дорожная карта пилота Shadow Mode">
          <table className="data-table roadmap-table">
            <thead>
              <tr>
                <th>Этап</th>
                <th>Режим</th>
                <th>ФГИС</th>
                <th>KPI и результат</th>
              </tr>
            </thead>
            <tbody>
              {(displayContract.shadow_mode_roadmap ?? []).map((st) => (
                <tr key={st.stage}>
                  <td>
                    <strong>{st.stage}</strong>
                    <div className="meta-line">{st.period}</div>
                  </td>
                  <td><span className="badge badge-MODEL">{st.mode}</span></td>
                  <td><span className="badge badge-FACT_2026">{st.fgis_write ? "Запись" : "Нет записи"}</span></td>
                  <td>
                    <div>{st.deliverable}</div>
                    <div className="meta-line">
                      <strong>{st.kpi}</strong>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Live Contract Validator */}
      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Валидатор JSON-контракта</h3>
          {syntaxErr ? (
            <span className="badge badge-CRITICAL">Ошибка JSON</span>
          ) : validation ? (
            <span className={`badge ${validation.valid ? "badge-FACT_2026" : "badge-CRITICAL"}`}>
              {validation.valid
                ? `Валиден (${validation.passed_count}/${validation.total_checks})`
                : `Нарушения (${validation.passed_count}/${validation.total_checks})`}
            </span>
          ) : null}
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
          <button type="button" className="btn btn-xs" onClick={() => void runValidation(editorText)}>
            Проверить
          </button>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => {
              const raw = JSON.stringify(displayContract, null, 2);
              setEditorText(raw);
              void runValidation(raw);
            }}
          >
            Актуальный пакет
          </button>
          <button type="button" className="btn btn-danger btn-xs" onClick={handleLoadBroken}>
            Тест нарушения
          </button>
        </div>

        <textarea
          className="code-editor"
          value={editorText}
          onChange={(e) => setEditorText(e.target.value)}
          spellCheck={false}
          aria-label="Редактор JSON-контракта"
        />

        <div className="check-list">
          {syntaxErr && (
            <div className="check-item fail">
              <X size={14} style={{ flexShrink: 0, marginTop: 2, color: "var(--status-danger)" }} />
              <div><strong>Невалидный JSON:</strong> {syntaxErr}</div>
            </div>
          )}
          {validation?.checks.map((ch) => (
            <div key={ch.rule} className={`check-item ${ch.passed ? "pass" : "fail"}`}>
              {ch.passed ? (
                <Check size={14} style={{ flexShrink: 0, marginTop: 2, color: "var(--status-success)" }} />
              ) : (
                <X size={14} style={{ flexShrink: 0, marginTop: 2, color: "var(--status-danger)" }} />
              )}
              <div>
                <strong className="mono">{ch.rule}</strong>
                <div className="meta-line" style={{ marginTop: 1 }}>{ch.detail}</div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
