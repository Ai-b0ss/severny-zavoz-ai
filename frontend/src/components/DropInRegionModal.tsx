import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  Compass,
  Download,
  FileJson,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api, fmt, type DropInRegionResponse, type RegionItem } from "../api/client";

interface DropInRegionModalProps {
  open: boolean;
  onClose: () => void;
  dynamicRegions: RegionItem[];
  onLoaded: (res: DropInRegionResponse) => void;
  onSelectRegion: (rid: string) => void;
  onRemoved: (rid: string) => void;
}

export function DropInRegionModal({
  open,
  onClose,
  dynamicRegions,
  onLoaded,
  onSelectRegion,
  onRemoved,
}: DropInRegionModalProps) {
  const [loadingKolyma, setLoadingKolyma] = useState(false);
  const [uploadingFile, setUploadingFile] = useState(false);
  const [downloadingTpl, setDownloadingTpl] = useState(false);
  const [removingId, setRemovingId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setErrorMsg(null);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const handleLoadKolyma = async () => {
    setErrorMsg(null);
    setLoadingKolyma(true);
    try {
      const tpl = await api.regionTemplateKolyma();
      const res = await api.dropInRegion(tpl);
      onLoaded(res);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Не удалось загрузить Колымский бассейн");
    } finally {
      setLoadingKolyma(false);
    }
  };

  const handleDownloadTemplate = async () => {
    setErrorMsg(null);
    setDownloadingTpl(true);
    try {
      const tpl = await api.regionTemplateKolyma();
      const blob = new Blob([JSON.stringify(tpl, null, 2)], {
        type: "application/json;charset=utf-8",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "kolyma_2026_template.json";
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Не удалось скачать шаблон JSON");
    } finally {
      setDownloadingTpl(false);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    // Reset input value so selecting the same file again still triggers onChange
    e.target.value = "";
    if (!file) return;

    setErrorMsg(null);
    setUploadingFile(true);
    try {
      const text = await file.text();
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch (parseErr) {
        throw new Error(
          `Ошибка синтаксиса JSON в файле «${file.name}»: ${
            parseErr instanceof Error ? parseErr.message : "некорректный JSON"
          }`
        );
      }
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("Корневой элемент JSON должен быть объектом конфигурации бассейна.");
      }
      const res = await api.dropInRegion(parsed as Record<string, unknown>);
      onLoaded(res);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Ошибка загрузки JSON-бассейна");
    } finally {
      setUploadingFile(false);
    }
  };

  const handleRemoveDynamic = async (rid: string) => {
    setErrorMsg(null);
    setRemovingId(rid);
    try {
      await api.removeDropInRegion(rid);
      onRemoved(rid);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Не удалось выгрузить динамический регион");
    } finally {
      setRemovingId(null);
    }
  };

  const kolymaLoaded = dynamicRegions.some((r) => r.region_id === "kolyma_2026");

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Загрузить 3-й регион без правки кода"
      data-testid="dropin-region-modal"
      onClick={onClose}
    >
      <div className="dropin-modal" onClick={(e) => e.stopPropagation()}>
        <div className="dropin-modal-head">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span className="dropin-head-icon">
              <Compass size={16} />
            </span>
            <div>
              <h2 className="dropin-modal-title">Подключить новый речной бассейн (Drop-in)</h2>
              <div className="card-sub">
                Универсальный движок: ML-прогноз + HiGHS MILP без правки кода и перезапуска
              </div>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            style={{ width: 28, height: 28, boxShadow: "none" }}
            onClick={onClose}
            aria-label="Закрыть окно"
          >
            <X size={15} />
          </button>
        </div>

        <div className="dropin-modal-body">
          {errorMsg && (
            <div className="dropin-error" role="alert" data-testid="dropin-error">
              <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 1 }} />
              <div>
                <strong>Проверка JSON не пройдена</strong>
                <div className="mono" style={{ fontSize: 11, marginTop: 2 }}>
                  {errorMsg}
                </div>
              </div>
            </div>
          )}

          {/* Option 1: 1-Click Kolyma Basin */}
          <div className="dropin-option-card featured">
            <div className="row-between">
              <div>
                <div className="dropin-option-kicker mono">1-КЛИК ДЕМО ДЛЯ ЖЮРИ · kolyma_2026</div>
                <h3 className="dropin-option-title">Колымский бассейн (Зырянка / Черский)</h3>
              </div>
              {kolymaLoaded && (
                <span className="badge badge-success" style={{ fontSize: 11 }}>
                  <Check size={12} /> Загружен
                </span>
              )}
            </div>
            <p className="dropin-option-desc">
              Река Колыма (Зырянка, Среднеколымск, Черский), лимитирующий перекат Колымский / Зырянка,
              флот река/лихтеровка/зимник/авиа и гидрология — мгновенный прогноз и расчёт 411-ФЗ в HiGHS MILP.
            </p>
            <div className="dropin-option-actions">
              <button
                type="button"
                className="btn btn-primary"
                data-testid="dropin-load-kolyma-btn"
                disabled={loadingKolyma || uploadingFile}
                onClick={() => void handleLoadKolyma()}
              >
                {loadingKolyma ? <RefreshCw size={13} className="spin" /> : <Plus size={14} />}
                {kolymaLoaded ? "Перезагрузить Колыму" : "Загрузить Колыму (1 клик)"}
              </button>
              <button
                type="button"
                className="btn"
                data-testid="dropin-download-template-btn"
                disabled={downloadingTpl}
                onClick={() => void handleDownloadTemplate()}
              >
                <Download size={13} /> Скачать шаблон JSON (Колыма)
              </button>
            </div>
          </div>

          {/* Option 2: Upload Custom Basin JSON */}
          <div className="dropin-option-card">
            <div className="dropin-option-kicker mono">ПРОИЗВОЛЬНЫЙ РЕГИОН · JSON SCHEMA</div>
            <h3 className="dropin-option-title">
              <FileJson size={14} style={{ verticalAlign: "-2px", marginRight: 5 }} />
              Загрузить свой JSON-файл бассейна
            </h3>
            <p className="dropin-option-desc">
              Подключите любой 3-й или 4-й арктический бассейн (обязательные поля: <code>region_id</code>,{" "}
              <code>name</code>, <code>nodes[]</code>, <code>fleet[]</code>). Карта, прогноз, HiGHS MILP и
              стресс-тест заработают автоматически.
            </p>

            <label className="dropin-upload-zone">
              <input
                ref={fileInputRef}
                type="file"
                accept=".json,application/json"
                data-testid="dropin-file-input"
                className="dropin-file-input"
                disabled={uploadingFile || loadingKolyma}
                onChange={(e) => void handleFileChange(e)}
              />
              <span className="dropin-upload-inner">
                {uploadingFile ? (
                  <>
                    <RefreshCw size={16} className="spin" />
                    <span>Валидация схемы и расчёт HiGHS MILP…</span>
                  </>
                ) : (
                  <>
                    <Upload size={16} />
                    <span>
                      <strong>Выберите .json файл бассейна</strong> или перетащите сюда
                    </span>
                  </>
                )}
              </span>
            </label>
          </div>

          {/* Active Dynamic Regions Management */}
          {dynamicRegions.length > 0 && (
            <div className="dropin-dynamic-list">
              <div className="dropin-option-kicker mono" style={{ marginBottom: 6 }}>
                ЗАГРУЖЕННЫЕ ДИНАМИЧЕСКИЕ БАССЕЙНЫ ({dynamicRegions.length})
              </div>
              {dynamicRegions.map((reg) => (
                <div key={reg.region_id} className="dropin-dynamic-row">
                  <div style={{ minWidth: 0 }}>
                    <strong style={{ fontSize: 12.5 }}>{reg.short_name}</strong>
                    <div className="meta-line mono" style={{ marginTop: 1, fontSize: 11 }}>
                      {reg.region_id} · план {fmt(reg.planned_tons / 1000)} тыс. т
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => {
                        onSelectRegion(reg.region_id);
                        onClose();
                      }}
                    >
                      Перейти
                    </button>
                    <button
                      type="button"
                      className="btn btn-xs btn-danger"
                      data-testid={`dropin-remove-${reg.region_id}`}
                      disabled={removingId === reg.region_id}
                      onClick={() => void handleRemoveDynamic(reg.region_id)}
                      title="Удалить динамический регион из текущей сессии"
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
