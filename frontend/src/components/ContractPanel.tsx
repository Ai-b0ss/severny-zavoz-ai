import { useEffect, useState } from "react";
import {
  CheckCircle2,
  Copy,
  Download,
  ExternalLink,
  FileSpreadsheet,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  api,
  type ContractValidationResponse,
  type ExportContractResponse,
  type RerouteRequest,
} from "../api/client";

interface ContractPanelProps {
  regionId: string;
  request: RerouteRequest;
  contract: ExportContractResponse;
}

export function ContractPanel({ regionId, request, contract }: ContractPanelProps) {
  const [editorText, setEditorText] = useState("");
  const [validation, setValidation] = useState<ContractValidationResponse | null>(null);
  const [syntaxErr, setSyntaxErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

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
    const pretty = JSON.stringify(contract, null, 2);
    setEditorText(pretty);
    void runValidation(pretty);
  }, [contract]);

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
    const broken = structuredClone(contract) as unknown as Record<string, unknown>;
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
      {/* Exports */}
      <div className="card">
        <div className="card-head">
          <div>
            <h3 className="card-title">
              <FileSpreadsheet size={15} /> Выгрузка для штаба и API
            </h3>
            <div className="card-sub">Автономный контур обмена без вмешательства во ФГИС</div>
          </div>
          <span className="badge badge-FACT_2026">v{contract.contract_version}</span>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <a className="btn btn-primary" href={api.exportCsvUrl(regionId, request)}>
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

      {/* Shadow Mode Pilot Table */}
      <div className="card">
        <div className="card-head">
          <div>
            <h3 className="card-title">
              <ShieldCheck size={15} /> План пилота Shadow Mode
            </h3>
            <div className="card-sub">0 ПДн (152-ФЗ) · без write-back во ФГИС · без ФСТЭК № 17 на пилоте</div>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table roadmap-table">
            <thead>
              <tr>
                <th style={{ width: "26%" }}>Этап</th>
                <th style={{ width: "22%" }}>Режим</th>
                <th style={{ width: "18%" }}>ФГИС</th>
                <th style={{ width: "34%" }}>KPI</th>
              </tr>
            </thead>
            <tbody>
              {(contract.shadow_mode_roadmap ?? []).map((st) => (
                <tr key={st.stage}>
                  <td>
                    <strong>{st.stage}</strong>
                    <div className="meta-line">{st.period}</div>
                  </td>
                  <td><span className="badge badge-MODEL">{st.mode}</span></td>
                  <td><span className="badge badge-FACT_2026">{st.fgis_write ? "Запись" : "Нет записи"}</span></td>
                  <td>
                    <div>{st.deliverable}</div>
                    <div className="meta-line"><strong>{st.kpi}</strong></div>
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
          <div>
            <h3 className="card-title">
              <ShieldAlert size={15} /> Валидатор JSON-контракта
            </h3>
            <div className="card-sub">Автопроверка ограничений 411-ФЗ, provenance и изоляции ФГИС</div>
          </div>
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
          <button type="button" className="btn btn-primary btn-xs" onClick={() => void runValidation(editorText)}>
            Проверить
          </button>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => {
              const raw = JSON.stringify(contract, null, 2);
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

        <div style={{ marginTop: 10 }}>
          {syntaxErr && (
            <div className="check-item fail">
              <XCircle size={15} style={{ flexShrink: 0, color: "var(--status-danger)" }} />
              <div><strong>Невалидный JSON:</strong> {syntaxErr}</div>
            </div>
          )}
          {validation?.checks.map((ch) => (
            <div key={ch.rule} className={`check-item ${ch.passed ? "pass" : "fail"}`}>
              {ch.passed ? (
                <CheckCircle2 size={15} style={{ flexShrink: 0, color: "var(--status-success)" }} />
              ) : (
                <XCircle size={15} style={{ flexShrink: 0, color: "var(--status-danger)" }} />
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
