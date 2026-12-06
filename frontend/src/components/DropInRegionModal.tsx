import { memo, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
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

const HEAD_LEFT_STYLE: React.CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 8,
  minWidth: 0,
};
const CLOSE_BTN_STYLE: React.CSSProperties = {
  boxShadow: "none",
  flexShrink: 0,
};
const ERR_ICON_STYLE: React.CSSProperties = { flexShrink: 0, marginTop: 1 };
const ERR_DETAIL_STYLE: React.CSSProperties = {
  fontSize: 12.5,
  marginTop: 2,
  overflowWrap: "anywhere",
};
const BADGE_SM_STYLE: React.CSSProperties = { fontSize: 12.5 };
const FILE_ICON_STYLE: React.CSSProperties = { verticalAlign: "-2px", marginRight: 5 };
const KICKER_MB_STYLE: React.CSSProperties = { marginBottom: 6 };
const DYNAMIC_INFO_STYLE: React.CSSProperties = { minWidth: 0 };
const DYNAMIC_NAME_STYLE: React.CSSProperties = { fontSize: 14.5 };
const DYNAMIC_META_STYLE: React.CSSProperties = { marginTop: 1, fontSize: 12.5 };
const DYNAMIC_ACTIONS_STYLE: React.CSSProperties = {
  display: "flex",
  gap: 6,
  flexShrink: 0,
  alignItems: "center",
};
const MODAL_BODY_STYLE: React.CSSProperties = { overscrollBehavior: "contain" };

export const DropInRegionModal = memo(function DropInRegionModal({
  open,
  onClose,
  dynamicRegions,
  onLoaded,
  onSelectRegion,
  onRemoved,
}: DropInRegionModalProps) {
  const [loadingKolyma, setLoadingKolyma] = useState<boolean>(false);
  const [uploadingFile, setUploadingFile] = useState<boolean>(false);
  const [downloadingTpl, setDownloadingTpl] = useState<boolean>(false);
  const [removingId, setRemovingId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const modalCardRef = useRef<HTMLDivElement | null>(null);
  const previouslyFocusedRef = useRef<HTMLElement | null>(null);
  const pressedBackdropRef = useRef<boolean>(false);

  const titleId = useId();
  const fileInputId = useId();

  // Focus management + Escape dismissal
  useEffect(() => {
    if (!open) return;
    setErrorMsg(null);
    setIsDragOver(false);
    previouslyFocusedRef.current = document.activeElement as HTMLElement | null;
    modalCardRef.current?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      previouslyFocusedRef.current?.focus();
    };
  }, [open, onClose]);

  const isBusy = loadingKolyma || uploadingFile;

  const kolymaLoaded = useMemo(
    () => dynamicRegions.some((r) => r.region_id === "kolyma_2026"),
    [dynamicRegions]
  );

  const processJsonFile = useCallback(
    async (file: File) => {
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
    },
    [onLoaded, onClose]
  );

  const handleLoadKolyma = useCallback(async () => {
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
  }, [onLoaded, onClose]);

  const handleDownloadTemplate = useCallback(async () => {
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
  }, []);

  const handleFileChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      // Reset input value so selecting the same file again still triggers onChange
      e.target.value = "";
      if (!file) return;
      void processJsonFile(file);
    },
    [processJsonFile]
  );

  const handleDragOver = useCallback(
    (e: React.DragEvent<HTMLLabelElement>) => {
      e.preventDefault();
      if (!isBusy) setIsDragOver(true);
    },
    [isBusy]
  );

  const handleDragLeave = useCallback((e: React.DragEvent<HTMLLabelElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      setIsDragOver(false);
    }
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLLabelElement>) => {
      e.preventDefault();
      setIsDragOver(false);
      if (isBusy) return;
      const file = e.dataTransfer.files?.[0];
      if (file) void processJsonFile(file);
    },
    [isBusy, processJsonFile]
  );

  const handleRemoveDynamic = useCallback(
    async (rid: string) => {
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
    },
    [onRemoved]
  );

  const handleSelectDynamic = useCallback(
    (rid: string) => {
      onSelectRegion(rid);
      onClose();
    },
    [onSelectRegion, onClose]
  );

  // Require both press and release on backdrop so a text-selection drag never dismisses the modal
  const handleBackdropPointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    pressedBackdropRef.current = e.target === e.currentTarget;
  }, []);

  const handleBackdropClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      if (pressedBackdropRef.current && e.target === e.currentTarget) {
        onClose();
      }
      pressedBackdropRef.current = false;
    },
    [onClose]
  );

  const stopPropagation = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    e.stopPropagation();
  }, []);

  const onKolymaClick = useCallback(() => {
    void handleLoadKolyma();
  }, [handleLoadKolyma]);

  const onDownloadTplClick = useCallback(() => {
    void handleDownloadTemplate();
  }, [handleDownloadTemplate]);

  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      data-testid="dropin-region-modal"
      onPointerDown={handleBackdropPointerDown}
      onClick={handleBackdropClick}
    >
      <div
        ref={modalCardRef}
        className="dropin-modal"
        tabIndex={-1}
        onClick={stopPropagation}
      >
        <div className="dropin-modal-head">
          <div style={HEAD_LEFT_STYLE}>
            <span className="dropin-head-icon" aria-hidden="true">
              <Compass size={16} />
            </span>
            <div style={DYNAMIC_INFO_STYLE}>
              <h2 id={titleId} className="dropin-modal-title">
                Подключить новый речной бассейн (Drop-in)
              </h2>
              <div className="card-sub">
                ML-прогноз + HiGHS MILP без правки кода и перезапуска
              </div>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            style={CLOSE_BTN_STYLE}
            onClick={onClose}
            aria-label="Закрыть окно"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        <div className="dropin-modal-body" style={MODAL_BODY_STYLE}>
          {errorMsg && (
            <div className="dropin-error state-error" role="alert" data-testid="dropin-error">
              <AlertTriangle size={15} style={ERR_ICON_STYLE} aria-hidden="true" />
              <div style={DYNAMIC_INFO_STYLE}>
                <strong>Проверка JSON не пройдена</strong>
                <div className="mono" style={ERR_DETAIL_STYLE}>
                  {errorMsg}
                </div>
              </div>
            </div>
          )}

          {/* Option 1: 1-Click Kolyma Basin */}
          <div className="dropin-option-card featured">
            <div className="row-between">
              <div style={DYNAMIC_INFO_STYLE}>
                <div className="dropin-option-kicker mono tabular-nums">
                  1-КЛИК ДЕМО · kolyma_2026
                </div>
                <h3 className="dropin-option-title">Колымский бассейн (Зырянка / Черский)</h3>
              </div>
              {kolymaLoaded ? (
                <span className="badge badge-success" style={BADGE_SM_STYLE}>
                  <Check size={12} aria-hidden="true" /> Загружен
                </span>
              ) : (
                <span className="badge badge-ASSUMPTION" style={BADGE_SM_STYLE}>
                  ASSUMPTION
                </span>
              )}
            </div>
            <p className="dropin-option-desc">
              Река Колыма (Зырянка, Среднеколымск, Черский), перекат Колымский / Зырянка, флот
              река/лихтеровка/зимник/авиа — мгновенный прогноз и расчёт 411-ФЗ в HiGHS MILP.
            </p>
            <div className="dropin-option-actions">
              <button
                type="button"
                className="btn btn-primary"
                data-testid="dropin-load-kolyma-btn"
                disabled={isBusy}
                aria-busy={loadingKolyma}
                onClick={onKolymaClick}
              >
                {loadingKolyma ? (
                  <RefreshCw size={13} className="spin" aria-hidden="true" />
                ) : (
                  <Plus size={14} aria-hidden="true" />
                )}
                {kolymaLoaded ? "Перезагрузить Колыму" : "Загрузить Колыму (1 клик)"}
              </button>
              <button
                type="button"
                className="btn"
                data-testid="dropin-download-template-btn"
                disabled={downloadingTpl}
                aria-busy={downloadingTpl}
                onClick={onDownloadTplClick}
              >
                <Download size={13} aria-hidden="true" /> Скачать шаблон JSON (Колыма)
              </button>
            </div>
          </div>

          {/* Option 2: Upload Custom Basin JSON */}
          <div className="dropin-option-card">
            <div className="dropin-option-kicker mono">ПРОИЗВОЛЬНЫЙ РЕГИОН · JSON SCHEMA</div>
            <h3 className="dropin-option-title">
              <FileJson size={14} style={FILE_ICON_STYLE} aria-hidden="true" />
              Загрузить свой JSON-файл бассейна
            </h3>
            <p className="dropin-option-desc">
              Подключите любой арктический бассейн (поля: <code>region_id</code>,{" "}
              <code>name</code>, <code>nodes[]</code>, <code>fleet[]</code>). Карта, прогноз, HiGHS
              MILP и стресс-тест запустятся автоматически.
            </p>

            <label
              htmlFor={fileInputId}
              className={`dropin-upload-zone${isDragOver ? " drag-over" : ""}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
            >
              <input
                id={fileInputId}
                ref={fileInputRef}
                type="file"
                accept=".json,application/json"
                data-testid="dropin-file-input"
                className="dropin-file-input"
                disabled={isBusy}
                onChange={handleFileChange}
              />
              <span className="dropin-upload-inner" aria-busy={uploadingFile}>
                {uploadingFile ? (
                  <>
                    <RefreshCw size={16} className="spin" aria-hidden="true" />
                    <span>Валидация схемы и расчёт HiGHS MILP…</span>
                  </>
                ) : (
                  <>
                    <Upload size={16} aria-hidden="true" />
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
              <div className="dropin-option-kicker mono tabular-nums" style={KICKER_MB_STYLE}>
                ЗАГРУЖЕННЫЕ ДИНАМИЧЕСКИЕ БАССЕЙНЫ ({dynamicRegions.length})
              </div>
              {dynamicRegions.map((reg) => (
                <div key={reg.region_id} className="dropin-dynamic-row">
                  <div style={DYNAMIC_INFO_STYLE}>
                    <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                      <strong style={DYNAMIC_NAME_STYLE}>{reg.short_name}</strong>
                      <span className={`badge badge-${reg.provenance}`} style={BADGE_SM_STYLE}>
                        {reg.provenance}
                      </span>
                    </div>
                    <div className="meta-line mono tabular-nums" style={DYNAMIC_META_STYLE}>
                      {reg.region_id} · план {fmt(reg.planned_tons / 1000)} тыс. т
                    </div>
                  </div>
                  <div style={DYNAMIC_ACTIONS_STYLE}>
                    <button
                      type="button"
                      className="btn btn-xs"
                      aria-label={`Перейти к бассейну ${reg.short_name}`}
                      onClick={() => handleSelectDynamic(reg.region_id)}
                    >
                      Перейти
                    </button>
                    <button
                      type="button"
                      className="btn btn-xs btn-danger"
                      data-testid={`dropin-remove-${reg.region_id}`}
                      disabled={removingId === reg.region_id}
                      aria-busy={removingId === reg.region_id}
                      onClick={() => void handleRemoveDynamic(reg.region_id)}
                      aria-label={`Удалить динамический бассейн ${reg.short_name}`}
                      title="Удалить динамический регион из текущей сессии"
                    >
                      <Trash2 size={12} aria-hidden="true" />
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
});

DropInRegionModal.displayName = "DropInRegionModal";
