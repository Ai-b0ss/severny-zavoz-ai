import { useCallback, useEffect, useRef, useState } from "react";
import { Expand, ImageOff, MoveHorizontal, Satellite, X } from "lucide-react";
import { fmt, fmt2, fmtInt, fmtSigned, type SentinelEvenkiaResponse } from "../api/client";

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

const fmtFixed2 = (n: number) =>
  new Intl.NumberFormat("ru-RU", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(n);

function localizeRuDecimals(text: string): string {
  // Convert decimal dots (e.g. 24.8%, 23.52, 6.10) to Russian commas while preserving DD.MM.YYYY dates
  return text.replace(/(?<!\d\.)(\d+)\.(\d+)(?!\.\d)/g, "$1,$2");
}

function fmtShortDate(iso: string): string {
  const parts = iso.split("-");
  if (parts.length !== 3) return iso;
  return `${parts[2]}.${parts[1]}`;
}

function deriveSentinelTitle(location?: string): string {
  const raw = (location ?? "").trim();
  if (!raw) return "ДЗЗ Sentinel-2";
  const parenMatch = raw.match(/\(([^)]+)\)/);
  const candidate = (parenMatch ? parenMatch[1] : raw).split(",")[0].trim();
  return candidate ? `ДЗЗ Sentinel-2: ${candidate}` : "ДЗЗ Sentinel-2";
}

export function SentinelCompareSlider({ sentinel }: SentinelCompareSliderProps) {
  const [mode, setMode] = useState<SentinelViewMode>("wipe");
  const [splitPct, setSplitPct] = useState<number>(52);
  const [crops, setCrops] = useState<CroppedPanels | null>(null);
  const [imgErr, setImgErr] = useState(false);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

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
        // Graceful fallback to original full <img> if canvas export is restricted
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
  }, [sentinel.asset_image]);

  useEffect(() => {
    if (!lightboxOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightboxOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightboxOpen]);

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const raw = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(5, Math.min(95, raw)));
  }, []);

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateSplitFromClientX(e.clientX);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateSplitFromClientX(e.clientX);
  };

  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const onKeyDownSlider = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 12 : 4;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplitPct((v) => Math.max(5, v - step));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplitPct((v) => Math.min(95, v + step));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplitPct(5);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplitPct(95);
    }
  };

  const hiDateShort = fmtShortDate(sentinel.high_water.date);
  const loDateShort = fmtShortDate(sentinel.low_water.date);
  const exposedShoals = sentinel.delta.exposed_shoals_km2;
  const transects = sentinel.transects_count;
  const tile = sentinel.mgrs_tile;

  return (
    <div className="card sentinel-card" data-testid="sentinel-evenkia-card">
      <div className="card-head">
        <div>
          <h3 className="card-title">
            <Satellite size={15} style={{ flexShrink: 0 }} /> {deriveSentinelTitle(sentinel.location)}
          </h3>
          <div className="card-sub">
            {sentinel.location}
            {transects ? ` · ${fmtInt(transects)} створов` : ""}
            {tile ? ` · тайл ${tile}` : ""}
          </div>
        </div>
        <span className="badge badge-FACT_SENTINEL2_STAC mono">{sentinel.provenance}</span>
      </div>

      {/* 3-Mode Segmented Switch */}
      <div className="sentinel-toolbar">
        <div className="segmented" role="tablist" aria-label="Режим просмотра ДЗЗ Sentinel-2">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "wipe"}
            className={`seg-btn ${mode === "wipe" ? "active" : ""}`}
            onClick={() => setMode("wipe")}
          >
            Шторка {hiDateShort} ↔ {loDateShort}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "shoals"}
            className={`seg-btn ${mode === "shoals" ? "active" : ""}`}
            onClick={() => setMode("shoals")}
          >
            Отмели MNDWI
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "full"}
            className={`seg-btn ${mode === "full" ? "active" : ""}`}
            onClick={() => setMode("full")}
          >
            3 панели + Лупа
          </button>
        </div>
      </div>

      {/* Interactive Viewer Stage */}
      <div className="sentinel-img-wrap">
        {imgErr ? (
          <div className="sentinel-img-fallback">
            <ImageOff size={18} />
            <span>Снимок сравнения Sentinel-2 временно недоступен</span>
          </div>
        ) : mode === "wipe" ? (
          <div
            ref={stageRef}
            className="sentinel-wipe-stage"
            role="slider"
            tabIndex={0}
            aria-label={`Шторка сравнения Sentinel-2: паводок ${hiDateShort} и межень ${loDateShort}`}
            aria-valuemin={5}
            aria-valuemax={95}
            aria-valuenow={Math.round(splitPct)}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onKeyDown={onKeyDownSlider}
          >
            {/* Base layer: Low Water (28.07) */}
            <img
              src={crops?.lowUrl ?? sentinel.asset_image}
              alt={`Sentinel-2 L2A межень ${sentinel.low_water.date}: ${sentinel.location}`}
              className="sentinel-wipe-img"
              draggable={false}
              loading="eager"
              onError={() => setImgErr(true)}
            />

            {/* Clipped top layer: High Water (11.06) */}
            {crops?.highUrl && (
              <img
                src={crops.highUrl}
                alt={`Sentinel-2 L2A паводок ${sentinel.high_water.date}: ${sentinel.location}`}
                className="sentinel-wipe-img sentinel-wipe-top"
                style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                draggable={false}
                loading="eager"
              />
            )}

            {/* Corner telemetry pills */}
            <span className="sentinel-corner-pill left mono">
              {hiDateShort} · {fmtInt(Math.round(sentinel.high_water.water_width_proxy_m))} м
              {sentinel.high_water.water_area_km2 != null
                ? ` · ${fmt(sentinel.high_water.water_area_km2)} км²`
                : ""}
            </span>
            <span className="sentinel-corner-pill right mono">
              {loDateShort} · {fmtInt(Math.round(sentinel.low_water.water_width_proxy_m))} м
              {sentinel.low_water.water_area_km2 != null
                ? ` · ${fmt(sentinel.low_water.water_area_km2)} км²`
                : ""}
            </span>

            {/* Vertical Wipe Divider + Handle */}
            <div className="sentinel-wipe-line" style={{ left: `${splitPct}%` }} aria-hidden="true">
              <span className="sentinel-wipe-knob">
                <MoveHorizontal size={13} />
              </span>
            </div>
          </div>
        ) : mode === "shoals" ? (
          <div className="sentinel-single-stage">
            <img
              src={crops?.shoalsUrl ?? sentinel.asset_image}
              alt={`MNDWI-дифференциал обнажённых отмелей у ${sentinel.location}`}
              className="sentinel-img"
              loading="eager"
              onError={() => setImgErr(true)}
            />
            <div className="sentinel-shoals-caption">
              <span>
                <i className="dot-mini" style={{ background: "#22d3ee" }} /> Остаточное русло ({loDateShort})
              </span>
              <span>
                <i className="dot-mini" style={{ background: "#fb4844" }} /> Обнажённые отмели:{" "}
                <strong className="mono">{exposedShoals != null ? `${fmtFixed2(exposedShoals)} км²` : "—"}</strong>
              </span>
            </div>
          </div>
        ) : (
          <div className="sentinel-full-stage">
            <img
              src={sentinel.asset_image}
              alt={`Sentinel-2 L2A полный отчёт (3 панели): ${sentinel.location}`}
              className="sentinel-img sentinel-clickable"
              loading="eager"
              onClick={() => setLightboxOpen(true)}
              onError={() => setImgErr(true)}
            />
            <button
              type="button"
              className="btn btn-xs sentinel-zoom-btn"
              onClick={() => setLightboxOpen(true)}
              title="Открыть в полном разрешении (1920×1040)"
            >
              <Expand size={12} /> Лупа 1920×1040
            </button>
          </div>
        )}
      </div>

      {/* 4 Sentinel KPI Cells including Exposed Shoals 6,10 km² */}
      <div className="sentinel-delta-grid sentinel-delta-grid-4">
        <div className="sentinel-delta-cell">
          <span className="sentinel-delta-label">Площадь воды</span>
          <strong
            className={`mono sentinel-delta-val ${
              sentinel.delta.water_area_change_pct < 0 ? "danger" : "ok"
            }`}
          >
            {fmtSigned(sentinel.delta.water_area_change_pct)}%
          </strong>
        </div>
        <div className="sentinel-delta-cell">
          <span className="sentinel-delta-label">Ширина русла</span>
          <strong
            className={`mono sentinel-delta-val ${
              sentinel.delta.width_change_pct < 0 ? "danger" : "ok"
            }`}
          >
            {fmtSigned(sentinel.delta.width_change_pct)}%
          </strong>
        </div>
        <div className="sentinel-delta-cell">
          <span className="sentinel-delta-label">Обнажённые отмели</span>
          <strong className="mono sentinel-delta-val danger">
            {exposedShoals != null ? `${fmtFixed2(exposedShoals)} км²` : "—"}
          </strong>
        </div>
        <div className="sentinel-delta-cell">
          <span className="sentinel-delta-label">Интервал / тайл</span>
          <strong className="mono sentinel-delta-val">
            {sentinel.delta.days_between} сут{tile ? ` · ${tile}` : ""}
          </strong>
        </div>
      </div>

      <div className="sentinel-scenes-grid">
        {[
          { key: "high", scene: sentinel.high_water, tone: "high" },
          { key: "low", scene: sentinel.low_water, tone: "low" },
        ].map(({ key, scene, tone }) => (
          <div key={key} className="sentinel-scene-box">
            <div className="row-between">
              <span className={`sentinel-phase ${tone}`}>{scene.phase}</span>
              <strong className="mono" style={{ fontSize: 11.5 }}>
                {scene.date}
              </strong>
            </div>
            <div className="sentinel-scene-metrics mono">
              Облака {fmt2(scene.cloud_cover_pct)}% ·{" "}
              {scene.water_area_km2 != null
                ? `${fmt2(scene.water_area_km2)} км²`
                : `вода ${fmt2(scene.water_pixel_ratio * 100)}%`}{" "}
              · шир. {fmt(scene.water_width_proxy_m)} м
            </div>
            <div className="sentinel-stac mono" title={scene.stac_id}>
              {scene.stac_id}
            </div>
          </div>
        ))}
      </div>

      {sentinel.delta.summary_ru && (
        <div className="sentinel-summary">{localizeRuDecimals(sentinel.delta.summary_ru)}</div>
      )}
      {exposedShoals != null &&
        sentinel.high_water.water_area_km2 != null &&
        sentinel.low_water.water_area_km2 != null && (
          <div className="meta-line mono" data-testid="sentinel-shoals-footnote">
            {fmtFixed2(exposedShoals)} км² обнажённых отмелей (нетто-сжатие воды{" "}
            {fmtFixed2(Math.max(0, sentinel.high_water.water_area_km2 - sentinel.low_water.water_area_km2))} км² +{" "}
            {fmtFixed2(
              Math.max(
                0,
                exposedShoals - (sentinel.high_water.water_area_km2 - sentinel.low_water.water_area_km2)
              )
            )}{" "}
            км² смещение береговой кромки).
          </div>
        )}
      <div className="meta-line">
        <strong>Методика ({transects ? `${fmtInt(transects)} створов` : "MNDWI"}):</strong> {sentinel.methodology}
      </div>

      {/* Clean Light-Editorial Modal Lightbox */}
      {lightboxOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Спутниковый отчёт Sentinel-2 L2A (полное разрешение)"
          onClick={() => setLightboxOpen(false)}
        >
          <div className="sentinel-lightbox" onClick={(e) => e.stopPropagation()}>
            <div className="row-between" style={{ marginBottom: 10 }}>
              <div>
                <strong style={{ fontSize: 14 }}>
                  Sentinel-2B L2A · {sentinel.location}
                </strong>
                <div className="card-sub">
                  {sentinel.high_water.date} ↔ {sentinel.low_water.date}
                  {tile ? ` · тайл ${tile}` : ""}
                  {transects ? ` · ${fmtInt(transects)} створов` : ""}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-xs"
                onClick={() => setLightboxOpen(false)}
                aria-label="Закрыть просмотр"
              >
                <X size={14} /> Закрыть
              </button>
            </div>
            <img
              src={sentinel.asset_image}
              alt={`Sentinel-2 L2A полный снимок: ${sentinel.location}`}
              className="sentinel-lightbox-img"
            />
          </div>
        </div>
      )}
    </div>
  );
}
