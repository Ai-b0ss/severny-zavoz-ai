import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Expand,
  MoveHorizontal,
  Radar,
  RefreshCw,
  Satellite,
  X,
} from "lucide-react";
import {
  fmt,
  fmt2,
  fmtInt,
  fmtSigned,
  type SentinelEvenkiaResponse,
} from "../api/client";

interface SentinelCompareSliderProps {
  sentinel: SentinelEvenkiaResponse;
}

type SentinelViewMode = "wipe" | "shoals" | "full";

interface CroppedPanels {
  highUrl: string;
  lowUrl: string;
  shoalsUrl: string;
}

// Exact verified panel geometry inside 1920x1040 composite (cropped below y=206 to exclude baked top pills)
const SRC_W = 1920;
const SRC_H = 1040;
const PANEL_Y = 206;
const PANEL_W = 597;
const PANEL_H = 444;
const PANEL_XS = [40, 661, 1282] as const;
const SPLIT_MIN = 5;
const SPLIT_MAX = 95;
const SPLIT_INITIAL = 52;
const VIEW_MODES: readonly SentinelViewMode[] = ["wipe", "shoals", "full"];

const FMT_FIXED2 = new Intl.NumberFormat("ru-RU", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const STAGE_STYLE: React.CSSProperties = {
  touchAction: "none",
  contain: "layout style paint",
};

const ICON_NO_SHRINK: React.CSSProperties = { flexShrink: 0 };
const DOT_CHANNEL_STYLE: React.CSSProperties = { background: "#22d3ee" };
const DOT_SHOALS_STYLE: React.CSSProperties = { background: "#fb4844" };
const STAC_WRAP_STYLE: React.CSSProperties = { overflowWrap: "anywhere" };
const LIGHTBOX_HEAD_STYLE: React.CSSProperties = { marginBottom: 10 };
const LIGHTBOX_TITLE_STYLE: React.CSSProperties = { fontSize: 14 };
const SCENE_DATE_STYLE: React.CSSProperties = { fontSize: 11.5 };
const BADGE_ROW_STYLE: React.CSSProperties = {
  display: "flex",
  gap: 6,
  flexWrap: "wrap",
  alignItems: "center",
  justifyContent: "flex-end",
};
const DELTA_SUB_STYLE: React.CSSProperties = {
  fontSize: 10.5,
  lineHeight: "14px",
  color: "var(--text-muted)",
};
const CARD_CONTAIN_STYLE: React.CSSProperties = { contain: "layout style" };

function fmtFixed2(n: number): string {
  return FMT_FIXED2.format(n);
}

function localizeRuDecimals(text: string): string {
  // Convert decimal dots (e.g. 24.8%, 23.52, 6.10) to Russian commas while preserving DD.MM.YYYY dates
  return text.replace(/(?<!\d\.)(\d+)\.(\d+)(?!\.\d)/g, "$1,$2");
}

function fmtShortDate(iso: string): string {
  const parts = iso.split("-");
  if (parts.length !== 3) return iso;
  return `${parts[2]}.${parts[1]}`;
}

function fmtFullDateRu(iso?: string | null): string {
  if (!iso) return "—";
  const parts = iso.split("-");
  if (parts.length !== 3) return iso;
  return `${parts[2]}.${parts[1]}.${parts[0]}`;
}

function parseGridResolutionM(methodology: string | undefined, isSarPrimary: boolean): number {
  const m = (methodology ?? "").match(/сетка\s*(\d+)\s*м/i);
  if (m) {
    const parsed = Number(m[1]);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  return isSarPrimary ? 25 : 20;
}

function deriveSentinelTitle(location: string | undefined, isSarPrimary: boolean): string {
  const prefix = isSarPrimary ? "ДЗЗ Sentinel-1 SAR" : "ДЗЗ Sentinel-2";
  const raw = (location ?? "").trim();
  if (!raw) return prefix;
  const parenMatch = raw.match(/\(([^)]+)\)/);
  const candidate = (parenMatch ? parenMatch[1] : raw).split(",")[0].trim();
  return candidate ? `${prefix}: ${candidate}` : prefix;
}

function extractPanelDataUrl(
  img: HTMLImageElement,
  x: number,
  y: number,
  w: number,
  h: number
): string {
  const nw = img.naturalWidth || SRC_W;
  const nh = img.naturalHeight || SRC_H;
  // Scale uniformly by width ratio so trimming bottom footer preserves exact top panel Y=206..650
  const scale = nw / SRC_W;
  const sx = Math.round(x * scale);
  const sy = Math.round(y * scale);
  const sw = Math.max(1, Math.min(nw - sx, Math.round(w * scale)));
  const sh = Math.max(1, Math.min(nh - sy, Math.round(h * scale)));
  const canvas = document.createElement("canvas");
  canvas.width = sw;
  canvas.height = sh;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
  return canvas.toDataURL("image/png");
}

function clampSplit(value: number): number {
  return Math.max(SPLIT_MIN, Math.min(SPLIT_MAX, value));
}

export const SentinelCompareSlider = memo(function SentinelCompareSlider({
  sentinel,
}: SentinelCompareSliderProps) {
  const [mode, setMode] = useState<SentinelViewMode>("wipe");
  const [splitPct, setSplitPct] = useState<number>(SPLIT_INITIAL);
  const [crops, setCrops] = useState<CroppedPanels | null>(null);
  const [imgErr, setImgErr] = useState<boolean>(false);
  const [retrySeq, setRetrySeq] = useState<number>(0);
  const [lightboxOpen, setLightboxOpen] = useState<boolean>(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const topImgRef = useRef<HTMLImageElement | null>(null);
  const lineRef = useRef<HTMLDivElement | null>(null);
  const stageRectRef = useRef<DOMRect | null>(null);
  const splitPctRef = useRef<number>(SPLIT_INITIAL);
  const draggingRef = useRef<boolean>(false);
  const pressedBackdropRef = useRef<boolean>(false);
  const lightboxCloseRef = useRef<HTMLButtonElement | null>(null);
  const lastFocusedRef = useRef<HTMLElement | null>(null);

  // Derived telemetry memoized cleanly so pointer drag never recomputes strings/formatters
  const derived = useMemo(() => {
    const hi = sentinel.high_water;
    const lo = sentinel.low_water;
    const hiDateShort = fmtShortDate(hi.date);
    const loDateShort = fmtShortDate(lo.date);
    const hiWidthM = Math.round(hi.water_width_proxy_m);
    const loWidthM = Math.round(lo.water_width_proxy_m);
    const widthDeltaM = loWidthM - hiWidthM;
    const exposedShoals = sentinel.delta.exposed_shoals_km2 ?? null;
    const netShrinkKm2 =
      hi.water_area_km2 != null && lo.water_area_km2 != null
        ? Math.max(0, hi.water_area_km2 - lo.water_area_km2)
        : null;
    const bankShiftKm2 =
      exposedShoals != null && netShrinkKm2 != null
        ? Math.max(0, exposedShoals - netShrinkKm2)
        : null;

    const isSarPrimary =
      /SENTINEL1|SAR/i.test(sentinel.provenance ?? "") ||
      /Sentinel-1|SAR/i.test(sentinel.source ?? "");
    const sensorShort = isSarPrimary ? "Sentinel-1 SAR RTC" : "Sentinel-2 L2A";
    const resolutionM = parseGridResolutionM(sentinel.methodology, isSarPrimary);
    const sar = sentinel.sar_radar ?? null;
    const sarRivers = Array.from(
      new Set((sar?.corridors ?? []).map((c) => c.river).filter((r): r is string => Boolean(r)))
    );
    const sarPols = sar?.polarizations?.length ? sar.polarizations.join("/") : "VV/VH";
    const sarOrbitDir =
      sar?.orbit_direction === "descending"
        ? "desc."
        : sar?.orbit_direction === "ascending"
          ? "asc."
          : (sar?.orbit_direction ?? "");

    return {
      isSarPrimary,
      sensorShort,
      resolutionM,
      title: deriveSentinelTitle(sentinel.location, isSarPrimary),
      hiDateShort,
      loDateShort,
      hiWidthM,
      loWidthM,
      widthDeltaM,
      exposedShoals,
      netShrinkKm2,
      bankShiftKm2,
      transects: sentinel.transects_count ?? null,
      tile: sentinel.mgrs_tile ?? null,
      bboxAreaKm2: sentinel.bbox_area_km2 ?? null,
      localizedSummary: sentinel.delta.summary_ru
        ? localizeRuDecimals(sentinel.delta.summary_ru)
        : null,
      scenes: [
        { key: "high" as const, scene: hi, tone: "high" as const },
        { key: "low" as const, scene: lo, tone: "low" as const },
      ],
      sar,
      sarRivers,
      sarPols,
      sarOrbitDir,
      sliderAriaLabel: `Шторка сравнения ${sensorShort}: паводок ${hiDateShort} и межень ${loDateShort}`,
    };
  }, [sentinel]);

  // Synchronously update wipe geometry & ARIA readout without forcing React re-renders during drag
  const applySplitVisual = useCallback(
    (rawPct: number) => {
      const next = clampSplit(rawPct);
      splitPctRef.current = next;
      const rounded = Math.round(next);
      if (topImgRef.current) {
        topImgRef.current.style.clipPath = `inset(0 ${100 - next}% 0 0)`;
      }
      if (lineRef.current) {
        lineRef.current.style.left = `${next}%`;
      }
      if (stageRef.current) {
        stageRef.current.setAttribute("aria-valuenow", String(rounded));
        stageRef.current.setAttribute(
          "aria-valuetext",
          `${rounded}% паводок ${derived.hiDateShort}, ${100 - rounded}% межень ${derived.loDateShort}`
        );
      }
      return next;
    },
    [derived.hiDateShort, derived.loDateShort]
  );

  // Client-side offline cropping of the 3 exact pixel-aligned panels from the local PNG
  useEffect(() => {
    let cancelled = false;
    setImgErr(false);
    setCrops(null);

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      try {
        const highUrl = extractPanelDataUrl(img, PANEL_XS[0], PANEL_Y, PANEL_W, PANEL_H);
        const lowUrl = extractPanelDataUrl(img, PANEL_XS[1], PANEL_Y, PANEL_W, PANEL_H);
        const shoalsUrl = extractPanelDataUrl(img, PANEL_XS[2], PANEL_Y, PANEL_W, PANEL_H);
        if (highUrl && lowUrl && shoalsUrl) {
          setCrops({ highUrl, lowUrl, shoalsUrl });
        }
      } catch {
        setCrops(null);
      }
    };
    img.onerror = () => {
      if (!cancelled) setImgErr(true);
    };
    img.src = sentinel.asset_image;

    return () => {
      cancelled = true;
    };
  }, [sentinel.asset_image, retrySeq]);

  // Cache stage bounding rect via ResizeObserver to avoid layout thrashing on pointermove
  useEffect(() => {
    if (mode !== "wipe") return;
    const el = stageRef.current;
    if (!el) return;
    stageRectRef.current = el.getBoundingClientRect();
    applySplitVisual(splitPctRef.current);

    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      if (stageRef.current) {
        stageRectRef.current = stageRef.current.getBoundingClientRect();
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [mode, crops, applySplitVisual]);

  // Lightbox Escape handling + focus management (move focus in on open, restore on close)
  useEffect(() => {
    if (!lightboxOpen) return;
    lastFocusedRef.current = document.activeElement as HTMLElement | null;
    lightboxCloseRef.current?.focus();

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setLightboxOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      lastFocusedRef.current?.focus();
    };
  }, [lightboxOpen]);

  const updateSplitFromClientX = useCallback(
    (clientX: number) => {
      const el = stageRef.current;
      if (!el) return;
      const rect = stageRectRef.current ?? el.getBoundingClientRect();
      if (rect.width <= 0) return;
      const raw = ((clientX - rect.left) / rect.width) * 100;
      applySplitVisual(raw);
    },
    [applySplitVisual]
  );

  const onPointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      const el = e.currentTarget;
      stageRectRef.current = el.getBoundingClientRect();
      draggingRef.current = true;
      el.classList.add("dragging");
      try {
        el.setPointerCapture(e.pointerId);
      } catch {
        // Synthetic touch/pointer events may not carry a capturable pointerId
      }
      updateSplitFromClientX(e.clientX);
    },
    [updateSplitFromClientX]
  );

  const onPointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!draggingRef.current) return;
      updateSplitFromClientX(e.clientX);
    },
    [updateSplitFromClientX]
  );

  const onPointerUp = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    e.currentTarget.classList.remove("dragging");
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore synthetic capture release errors
    }
    setSplitPct(splitPctRef.current);
  }, []);

  const onKeyDownSlider = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      const step = e.shiftKey ? 12 : 4;
      let next: number | null = null;
      if (e.key === "ArrowLeft") {
        next = clampSplit(splitPctRef.current - step);
      } else if (e.key === "ArrowRight") {
        next = clampSplit(splitPctRef.current + step);
      } else if (e.key === "Home") {
        next = SPLIT_MIN;
      } else if (e.key === "End") {
        next = SPLIT_MAX;
      } else if (e.key === "PageDown") {
        next = clampSplit(splitPctRef.current - 15);
      } else if (e.key === "PageUp") {
        next = clampSplit(splitPctRef.current + 15);
      }
      if (next !== null) {
        e.preventDefault();
        const applied = applySplitVisual(next);
        setSplitPct(applied);
      }
    },
    [applySplitVisual]
  );

  const onTabListKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      const idx = VIEW_MODES.indexOf(mode);
      if (e.key === "ArrowRight") {
        e.preventDefault();
        setMode(VIEW_MODES[(idx + 1) % VIEW_MODES.length]);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        setMode(VIEW_MODES[(idx - 1 + VIEW_MODES.length) % VIEW_MODES.length]);
      }
    },
    [mode]
  );

  const handleModeWipe = useCallback(() => setMode("wipe"), []);
  const handleModeShoals = useCallback(() => setMode("shoals"), []);
  const handleModeFull = useCallback(() => setMode("full"), []);
  const handleOpenLightbox = useCallback(() => setLightboxOpen(true), []);
  const handleCloseLightbox = useCallback(() => setLightboxOpen(false), []);
  const handleImgError = useCallback(() => setImgErr(true), []);
  const handleRetryImg = useCallback(() => {
    setImgErr(false);
    setRetrySeq((n) => n + 1);
  }, []);

  // Require both press and release on backdrop so dragging text never dismisses lightbox
  const onBackdropPointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      pressedBackdropRef.current = e.target === e.currentTarget;
    },
    []
  );
  const onBackdropClick = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (pressedBackdropRef.current && e.target === e.currentTarget) {
      setLightboxOpen(false);
    }
    pressedBackdropRef.current = false;
  }, []);
  const stopPropagation = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    e.stopPropagation();
  }, []);

  const topImgStyle = useMemo<React.CSSProperties>(
    () => ({ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }),
    [splitPct]
  );
  const wipeLineStyle = useMemo<React.CSSProperties>(
    () => ({ left: `${splitPct}%` }),
    [splitPct]
  );

  const roundedSplit = Math.round(splitPct);
  const sliderValueText = `${roundedSplit}% паводок ${derived.hiDateShort}, ${100 - roundedSplit}% межень ${derived.loDateShort}`;

  return (
    <div
      className="card sentinel-card"
      data-testid="sentinel-evenkia-card"
      style={CARD_CONTAIN_STYLE}
    >
      <div className="card-head">
        <div>
          <h3 className="card-title">
            <Satellite size={15} style={ICON_NO_SHRINK} aria-hidden="true" />{" "}
            {derived.title}
          </h3>
          <div className="card-sub tabular-nums">
            {sentinel.location}
            {derived.transects ? ` · ${fmtInt(derived.transects)} створов` : ""}
            {derived.tile ? ` · ${derived.isSarPrimary ? "орбита" : "тайл"} ${derived.tile}` : ""} ·{" "}
            {derived.sensorShort} · {derived.resolutionM} м
          </div>
        </div>
        <div style={BADGE_ROW_STYLE}>
          <span className="badge badge-FACT_2026 mono tabular-nums">FACT_2026</span>
          <span
            className={`badge ${derived.isSarPrimary ? "badge-sar" : "badge-FACT_SENTINEL2_STAC"} mono tabular-nums`}
          >
            {sentinel.provenance}
          </span>
        </div>
      </div>

      {/* 3-Mode Segmented Switch */}
      <div className="sentinel-toolbar">
        <div
          className="segmented"
          role="tablist"
          aria-label={`Режим просмотра ДЗЗ ${derived.sensorShort}`}
          onKeyDown={onTabListKeyDown}
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === "wipe"}
            className={`seg-btn tabular-nums ${mode === "wipe" ? "active" : ""}`}
            onClick={handleModeWipe}
          >
            Шторка {derived.hiDateShort} ↔ {derived.loDateShort}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "shoals"}
            className={`seg-btn ${mode === "shoals" ? "active" : ""}`}
            onClick={handleModeShoals}
          >
            {derived.isSarPrimary ? `Отмели SAR ${derived.sarPols}` : "Отмели MNDWI"}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "full"}
            className={`seg-btn ${mode === "full" ? "active" : ""}`}
            onClick={handleModeFull}
          >
            3 панели + Лупа
          </button>
        </div>
      </div>

      {/* Interactive Viewer Stage */}
      <div className="sentinel-img-wrap">
        {imgErr ? (
          <div className="state-error sentinel-img-fallback" role="alert">
            <AlertTriangle size={16} style={ICON_NO_SHRINK} aria-hidden="true" />
            <div>
              <div className="state-title">Снимок {derived.sensorShort} временно недоступен</div>
              <div className="state-desc">
                Локальный артефакт ДЗЗ не загрузился. Телеметрия STAC ниже актуальна.
              </div>
            </div>
            <button type="button" className="btn btn-xs" onClick={handleRetryImg}>
              <RefreshCw size={12} aria-hidden="true" /> Повторить
            </button>
          </div>
        ) : mode === "wipe" ? (
          <div
            ref={stageRef}
            className="sentinel-wipe-stage"
            style={STAGE_STYLE}
            role="slider"
            tabIndex={0}
            aria-label={derived.sliderAriaLabel}
            aria-valuemin={SPLIT_MIN}
            aria-valuemax={SPLIT_MAX}
            aria-valuenow={roundedSplit}
            aria-valuetext={sliderValueText}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onKeyDown={onKeyDownSlider}
          >
            {/* Base layer: Low Water */}
            <img
              src={crops?.lowUrl ?? sentinel.asset_image}
              alt={`${derived.sensorShort} межень ${sentinel.low_water.date}: ${sentinel.location}`}
              className="sentinel-wipe-img"
              draggable={false}
              loading="eager"
              onError={handleImgError}
            />

            {/* Clipped top layer: High Water */}
            {crops?.highUrl && (
              <img
                ref={topImgRef}
                src={crops.highUrl}
                alt={`${derived.sensorShort} паводок ${sentinel.high_water.date}: ${sentinel.location}`}
                className="sentinel-wipe-img sentinel-wipe-top"
                style={topImgStyle}
                draggable={false}
                loading="eager"
              />
            )}

            {/* Corner telemetry pills */}
            <span className="sentinel-corner-pill left mono tabular-nums">
              {derived.hiDateShort} · {fmtInt(derived.hiWidthM)} м
              {sentinel.high_water.water_area_km2 != null
                ? ` · ${fmt(sentinel.high_water.water_area_km2)} км²`
                : ""}
            </span>
            <span className="sentinel-corner-pill right mono tabular-nums">
              {derived.loDateShort} · {fmtInt(derived.loWidthM)} м
              {sentinel.low_water.water_area_km2 != null
                ? ` · ${fmt(sentinel.low_water.water_area_km2)} км²`
                : ""}
            </span>

            {/* Vertical Wipe Divider + Handle */}
            <div
              ref={lineRef}
              className="sentinel-wipe-line"
              style={wipeLineStyle}
              aria-hidden="true"
            >
              <span className="sentinel-wipe-knob">
                <MoveHorizontal size={14} aria-hidden="true" />
              </span>
            </div>
          </div>
        ) : mode === "shoals" ? (
          <div className="sentinel-single-stage">
            <img
              src={crops?.shoalsUrl ?? sentinel.asset_image}
              alt={`${derived.isSarPrimary ? "SAR-дифференциал" : "MNDWI-дифференциал"} обнажённых отмелей у ${sentinel.location}`}
              className="sentinel-img"
              loading="eager"
              onError={handleImgError}
            />
            <div className="sentinel-shoals-caption tabular-nums">
              <span>
                <i className="dot-mini" style={DOT_CHANNEL_STYLE} aria-hidden="true" /> Остаточное
                русло ({derived.loDateShort})
              </span>
              <span>
                <i className="dot-mini" style={DOT_SHOALS_STYLE} aria-hidden="true" /> Обнажённые
                отмели:{" "}
                <strong className="mono tabular-nums">
                  {derived.exposedShoals != null
                    ? `${fmtFixed2(derived.exposedShoals)} км²`
                    : "—"}
                </strong>
              </span>
            </div>
          </div>
        ) : (
          <div className="sentinel-full-stage">
            <img
              src={sentinel.asset_image}
              alt={`${derived.sensorShort} полный отчёт (3 панели): ${sentinel.location}`}
              className="sentinel-img sentinel-clickable"
              loading="eager"
              onClick={handleOpenLightbox}
              onError={handleImgError}
            />
            <button
              type="button"
              className="btn btn-xs sentinel-zoom-btn tabular-nums"
              onClick={handleOpenLightbox}
              title="Открыть в полном разрешении (1920×1040)"
            >
              <Expand size={12} aria-hidden="true" /> Лупа 1920×1040
            </button>
          </div>
        )}
      </div>

      {/* 4 Sentinel-2 Optical KPI Cells */}
      <div className="sentinel-delta-grid sentinel-delta-grid-4">
        <div className="sentinel-delta-cell">
          <span className="sentinel-delta-label">Площадь воды</span>
          <strong
            className={`mono tabular-nums sentinel-delta-val ${
              sentinel.delta.water_area_change_pct < 0 ? "danger" : "ok"
            }`}
          >
            {fmtSigned(sentinel.delta.water_area_change_pct)}%
          </strong>
          {sentinel.high_water.water_area_km2 != null &&
            sentinel.low_water.water_area_km2 != null && (
              <span className="mono tabular-nums" style={DELTA_SUB_STYLE}>
                {fmt2(sentinel.high_water.water_area_km2)} → {fmt2(sentinel.low_water.water_area_km2)}{" "}
                км²
              </span>
            )}
        </div>
        <div className="sentinel-delta-cell">
          <span className="sentinel-delta-label">Ширина русла</span>
          <strong
            className={`mono tabular-nums sentinel-delta-val ${
              sentinel.delta.width_change_pct < 0 ? "danger" : "ok"
            }`}
          >
            {fmtSigned(sentinel.delta.width_change_pct)}%
          </strong>
          <span className="mono tabular-nums" style={DELTA_SUB_STYLE}>
            {fmtInt(derived.hiWidthM)} → {fmtInt(derived.loWidthM)} м ({fmtSigned(derived.widthDeltaM)} м)
          </span>
        </div>
        <div className="sentinel-delta-cell">
          <span className="sentinel-delta-label">Обнажённые отмели</span>
          <strong className="mono tabular-nums sentinel-delta-val danger">
            {derived.exposedShoals != null ? `${fmtFixed2(derived.exposedShoals)} км²` : "—"}
          </strong>
          <span className="mono tabular-nums" style={DELTA_SUB_STYLE}>
            {derived.isSarPrimary
              ? `Sentinel-1 SAR RTC · ${derived.resolutionM} м`
              : `MNDWI · ${derived.resolutionM} м (±${derived.resolutionM} м)`}
          </span>
        </div>
        <div className="sentinel-delta-cell">
          <span className="sentinel-delta-label">
            {derived.isSarPrimary ? "Интервал / орбита" : "Интервал / тайл"}
          </span>
          <strong className="mono tabular-nums sentinel-delta-val">
            {sentinel.delta.days_between} сут{derived.tile ? ` · ${derived.tile}` : ""}
          </strong>
          <span className="mono tabular-nums" style={DELTA_SUB_STYLE}>
            {derived.transects
              ? `${fmtInt(derived.transects)} створов`
              : derived.isSarPrimary
                ? `SAR RTC ${derived.sarPols}`
                : "STAC L2A"}
          </span>
        </div>
      </div>

      {/* Primary Sensor Scene Pair */}
      <div className="sentinel-scenes-grid">
        {derived.scenes.map(({ key, scene, tone }) => (
          <div key={key} className="sentinel-scene-box">
            <div className="row-between">
              <span className={`sentinel-phase ${tone}`}>{scene.phase}</span>
              <strong className="mono tabular-nums" style={SCENE_DATE_STYLE}>
                {scene.date}
              </strong>
            </div>
            <div className="sentinel-scene-metrics mono tabular-nums">
              {scene.optical_cloud_cover_pct != null
                ? `Облака S2 ${fmt(scene.optical_cloud_cover_pct)}% (SAR 0%)`
                : `Облака ${fmt2(scene.cloud_cover_pct)}%`}{" "}
              ·{" "}
              {scene.water_area_km2 != null
                ? `${fmt2(scene.water_area_km2)} км²`
                : `вода ${fmt2(scene.water_pixel_ratio * 100)}%`}{" "}
              · шир. {fmt(scene.water_width_proxy_m)} м · пикс. воды{" "}
              {fmt2(scene.water_pixel_ratio * 100)}%
            </div>
          </div>
        ))}
      </div>
      <details className="meta-disclosure">
        <summary>Метаданные орбит (STAC ID)</summary>
        <div className="meta-disclosure-body">
          {derived.scenes.map(({ key, scene }) => (
            <div key={key} className="sentinel-stac mono" style={STAC_WRAP_STYLE}>
              {scene.phase}: {scene.stac_id}
            </div>
          ))}
          {derived.sar?.scene_id &&
            derived.sar.scene_id !== sentinel.low_water.stac_id &&
            derived.sar.scene_id !== sentinel.high_water.stac_id && (
              <div className="sentinel-stac mono" style={STAC_WRAP_STYLE}>
                Sentinel-1 SAR: {derived.sar.scene_id}
              </div>
            )}
          {derived.sar?.reference_scene_id &&
            derived.sar.reference_scene_id !== sentinel.high_water.stac_id && (
              <div className="sentinel-stac mono" style={STAC_WRAP_STYLE}>
                Sentinel-1 SAR (база): {derived.sar.reference_scene_id}
              </div>
            )}
        </div>
      </details>

      {/* All-Weather Sentinel-1 SAR C-Band Radar Verification (driven by live sentinel.sar_radar JSON) */}
      <div className="sentinel-sar-box" data-testid="sentinel-sar-panel">
        <div className="sentinel-sar-head row-between">
          <div style={{ display: "inline-flex", alignItems: "center", gap: 6, minWidth: 0 }}>
            <Radar size={14} style={ICON_NO_SHRINK} aria-hidden="true" />
            <strong style={{ fontSize: 12 }}>
              {derived.sar
                ? `Sentinel-1 SAR RTC · C-band (${derived.sarPols}) сквозь облака`
                : "Sentinel-1 SAR (C-band · всепогодный контур Арктики)"}
            </strong>
          </div>
          <div style={BADGE_ROW_STYLE}>
            <span className="badge badge-sar mono tabular-nums">
              {derived.isSarPrimary ? `SAR ${derived.resolutionM} м` : `SAR ${derived.sarPols}`}
            </span>
            <span className="badge badge-FACT_2026 mono tabular-nums">
              {derived.sar?.provenance ?? "FACT_SENTINEL1_SAR"}
            </span>
          </div>
        </div>

        {derived.sar ? (
          <>
            <div className="sentinel-sar-grid">
              <div className="sentinel-sar-cell">
                <span className="sentinel-delta-label">Орбита / каналы</span>
                <strong className="mono tabular-nums">
                  {fmtFullDateRu(derived.sar.date_utc)} · {derived.sarPols}
                </strong>
                <span className="mono tabular-nums" style={DELTA_SUB_STYLE}>
                  {derived.sar.relative_orbit != null
                    ? `R${String(derived.sar.relative_orbit).padStart(3, "0")} ${derived.sarOrbitDir}`
                    : "C-band RTC"}
                  {derived.isSarPrimary ? ` · ${derived.resolutionM} м` : ""}
                </span>
              </div>
              <div className="sentinel-sar-cell">
                <span className="sentinel-delta-label">Отмели SAR (RFC 7946)</span>
                <strong className="mono tabular-nums">
                  {derived.sar.shoals_count != null ? `${fmtInt(derived.sar.shoals_count)} полиг.` : "—"}
                  {derived.sar.total_shoal_area_km2 != null
                    ? ` · ${fmtFixed2(derived.sar.total_shoal_area_km2)} км²`
                    : ""}
                </strong>
                <span className="mono tabular-nums" style={DELTA_SUB_STYLE}>
                  {derived.sarRivers.length > 0
                    ? derived.sarRivers.join(" + ")
                    : "векторизовано на карте"}
                </span>
              </div>
              <div className="sentinel-sar-cell">
                <span className="sentinel-delta-label">Облачность S2 / фильтр</span>
                <strong className="mono tabular-nums">
                  {derived.sar.concurrent_s2_cloud_pct != null
                    ? `S2 ${Math.round(derived.sar.concurrent_s2_cloud_pct)}% (пробито)`
                    : "Всепогодный SAR"}
                </strong>
                <span className="mono tabular-nums" style={DELTA_SUB_STYLE}>
                  {derived.sar.stage2_outliers_removed != null
                    ? `−${fmtInt(derived.sar.stage2_outliers_removed)} выброс. (2-stage)`
                    : (derived.sar.optical_cloud_note_ru ?? "Lee + CC cleanup")}
                </span>
              </div>
            </div>
            <div className="meta-line tabular-nums">
              {derived.sar.optical_cloud_note_ru
                ? `Оптика S2 (${derived.sar.optical_cloud_note_ru}) перекрыта облачностью — радар Sentinel-1 SAR пробивает облака без потерь.`
                : "Радар Sentinel-1 SAR (C-band, VV/VH) подтверждает контуры отмелей сквозь арктическую облачность."}
            </div>
          </>
        ) : (
          <div className="meta-line tabular-nums">
            Радар Sentinel-1 SAR (C-band, VV/VH) обеспечивает всепогодный контроль ширины русла и ледостава при плотной арктической облачности и в полярную ночь.
          </div>
        )}
      </div>

      {derived.localizedSummary && (
        <div className="sentinel-summary tabular-nums">{derived.localizedSummary}</div>
      )}
      {derived.exposedShoals != null &&
        derived.netShrinkKm2 != null &&
        derived.bankShiftKm2 != null && (
          <div className="meta-line mono tabular-nums" data-testid="sentinel-shoals-footnote">
            {fmtFixed2(derived.exposedShoals)} км² обнажённых отмелей (нетто-сжатие воды{" "}
            {fmtFixed2(derived.netShrinkKm2)} км² + {fmtFixed2(derived.bankShiftKm2)} км² смещение
            береговой кромки).
          </div>
        )}
      <div className="meta-line">
        <strong>
          Методика (
          {derived.transects
            ? `${fmtInt(derived.transects)} створов`
            : derived.isSarPrimary
              ? "SAR RTC"
              : "MNDWI"}
          ):
        </strong>{" "}
        {sentinel.methodology}
      </div>

      {/* Accessible Modal Lightbox */}
      {lightboxOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={`Спутниковый отчёт ${derived.sensorShort} (полное разрешение)`}
          onPointerDown={onBackdropPointerDown}
          onClick={onBackdropClick}
        >
          <div className="sentinel-lightbox" onClick={stopPropagation}>
            <div className="row-between" style={LIGHTBOX_HEAD_STYLE}>
              <div>
                <strong style={LIGHTBOX_TITLE_STYLE}>
                  {derived.sensorShort} · {sentinel.location}
                </strong>
                <div className="card-sub tabular-nums">
                  {sentinel.high_water.date} ↔ {sentinel.low_water.date}
                  {derived.tile ? ` · ${derived.isSarPrimary ? "орбита" : "тайл"} ${derived.tile}` : ""}
                  {derived.transects ? ` · ${fmtInt(derived.transects)} створов` : ""}
                </div>
              </div>
              <button
                ref={lightboxCloseRef}
                type="button"
                className="btn btn-xs"
                onClick={handleCloseLightbox}
                aria-label="Закрыть просмотр"
              >
                <X size={14} aria-hidden="true" /> Закрыть
              </button>
            </div>
            <img
              src={sentinel.asset_image}
              alt={`${derived.sensorShort} полный снимок: ${sentinel.location}`}
              className="sentinel-lightbox-img"
            />
          </div>
        </div>
      )}
    </div>
  );
});

SentinelCompareSlider.displayName = "SentinelCompareSlider";
