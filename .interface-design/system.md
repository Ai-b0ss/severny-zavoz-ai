# Interface Design System — ГК Т1 «Северный завоз» (Arctic Dispatch Command Center)

## 1. Product Intent & Operator Context
- **Users:** Речные диспетчеры (ПАО «ЛОРП», АО «ЕРП»), штабы северного завоза (Якутия, Эвенкия, Колыма), техническое жюри.
- **Mode:** Shadow Mode (советчик 411-ФЗ, без записи во ФГИС, `OFFLINE_MODE=1`, 0 CDN).
- **Viewports:** Проектор `1440×900` / `1920×1080`, ноутбук `1366×768`, мобильный QR `390×844`, печатный Паспорт A4 Portrait.
- **Visual Character:** Инженерный пульт ГК Т1 — тихий архитектурный хром («quiet chrome, loud data»), волосяные 1px-разделители, максимальный контраст данных, ноль декоративного неона и крипто-фиолетового.

## 2. Brand & Semantic Palette (ГК Т1 · WCAG 2.1 AA/AAA)
- **Light Theme (Daylight / Projector Clarity):**
  - Canvas `--surface-paper`: `#F4F7FA` | Raised `--surface-raised`: `#FFFFFF` | Subtle `--surface-subtle`: `#EDF2F7`
  - Ink: Primary `#0F172A` (≥16:1), Secondary `#334155` (≥10:1), Muted `#475569` (≥7:1)
  - Primary ГК Т1 Blue: `#0056B3` (hover `#004494`, soft `#E6F0FA`)
  - Arctic Telemetry Cyan: `#0284C7` (soft `#E0F2FE`)
  - Borders via perceptual mixing: `color-mix(in oklab, #0F172A 11%, transparent)` (subtle), `22%` (strong)
- **Dark Theme (Arctic Command Center):**
  - Canvas `--surface-paper`: `#08111F` | Raised `--surface-raised`: `#0F1C30` | Subtle `--surface-subtle`: `#15253E`
  - Ink: Primary `#F1F5F9` (≥15:1), Secondary `#CBD5E1` (≥11:1), Muted `#94A3B8` (≥6:1)
  - Primary ГК Т1 Blue/Cyan: `#38BDF8` (text/accent) | Solid CTA `#1D6CE0` (hover `#1657B8`, white text ≥4.9:1)
  - Borders via perceptual mixing: `color-mix(in oklab, #F1F5F9 12%, transparent)` (subtle), `24%` (strong)
- **Semantic Status & Transport Modalities (ZERO purple neon!):**
  - River / Normal / `FACT_2026`: Emerald `#0E7449` (Light) / `#34D399` (Dark)
  - Lighterage / Caution / `ASSUMPTION`: Amber `#B45309` (Light) / `#FBBF24` (Dark)
  - Aviation / Grounding / `CRITICAL`: Crimson `#BE123C` (Light) / `#FB7185` (Dark)
  - Winter Road: Cold Arctic Steel-Indigo `#1D4ED8` (Light) / `#60A5FA` (Dark)
  - Sentinel-1 SAR Radar (unified on Map + Card): Radar Orange `#EA580C` (Light) / `#FB923C` (Dark)

## 3. Typography & Numeric Discipline (100% Offline)
- UI Sans: `"Inter Variable", "Inter Fallback", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` (`@fontsource-variable/inter`)
- Telemetry Mono: `"JetBrains Mono Variable", "JetBrains Mono Fallback", ui-monospace, monospace` (`@fontsource-variable/jetbrains-mono`)
- Zero-CLS metric-adjusted `@font-face` fallbacks (`size-adjust`, `ascent-override`, `descent-override`, `line-gap-override: 0%`).
- Mandatory `font-variant-numeric: tabular-nums` on EVERY ruble, ton, cm, meter, %, date, delta, and table column; right-align numeric columns (`text-align: end`).
- Russian locale: `Intl.NumberFormat("ru-RU")` (space thousands, decimal comma, typographic minus `−`), explicit `—` for empty values (never fake `0`).
- Optical polish: `text-wrap: balance` on titles, tight negative tracking (`-0.015em`) on KPIs.

## 4. Hierarchy, Spacing & Anti-Clutter Rules
- **3-Second Scan Rule:** Max 3 visual weight levels per card (1 Primary KPI/Title → 2 Status/Control → 3 Muted Meta). Max 1 `.btn-primary` per card.
- **No Card-Soup:** Flat 1px hairline cards (`1px solid var(--hairline)` / `var(--border-subtle)`; **не переопределять** существующий цветовой токен `--hairline` длиной `1px`!) on `--surface-paper`; drop shadows (`--shadow-float`, `--shadow-overlay`) ONLY on floating map HUD controls, popovers, and modals.
- **Hairline-Gap Instrument Strips:** Unified KPI grids use `gap: 1px; background: var(--border-subtle); border: 1px solid var(--border-subtle); overflow: hidden;` instead of floating shadowed mini-cards.
- **Badge Restraint:** Colored fills ONLY for critical risk (`CRITICAL`/`danger`) and primary provenance (`FACT_2026`/`MODEL`/`ASSUMPTION`/`SAR`, keeping WCAG 1.4.1 solid/dashed/dotted borders). Operational tags (days, voyages, draft ok, TPC) render as quiet monospace inline metadata (NO background box, NO colored dot).
- **Progressive Disclosure:** Long STAC Scene IDs, secondary methodology notes, ERA5/CUSUM formulas, and source lists live inside native `<details class="meta-disclosure">`.
- **Dock-Responsive Layout:** Apply `container-type: inline-size` on `.dock-scroll` so cards adapt to resized dock width (`380..760px`), not viewport width.
- **Touch & A11y:** `>= 44×44px` hit targets on `@media (pointer: coarse)` / `<= 640px`, zero horizontal overflow on `390×844`, instant crisp `:focus-visible` outlines (never animated), A4 `@media print` isolation intact.

## 5. Motion Physics Discipline
- **Hero Entry ONLY:** Smooth 3D Globe → 2D Mercator Arctic descent (`flyTo` + raster-to-vector crossfade + atmospheric sky).
- **Dashboard Micro-Interactions:** Compositor-only GPU properties (`opacity`, `transform`, `clip-path`, `stroke-dashoffset`). NEVER transition `width`/`height`.
- **Easing:** `--ease-out: cubic-bezier(0.23, 1, 0.32, 1)` (tabs, hovers, popovers); `--ease-drawer: cubic-bezier(0.32, 0.72, 0, 1)` (panels/modals); `--ease-in-out: cubic-bezier(0.77, 0, 0.175, 1)` (route draw / theme). ZERO `ease-in`, ZERO spring bounce/overshoot in operator controls.
- **Durations:** UI `< 300ms` (`--dur-fast: 160ms`, `--dur-base: 200ms`, `--dur-panel: 260ms`), asymmetric `exit < enter` (`110ms` / `140ms` / `200ms`), route draw `--dur-draw: 900ms`.
- **Reduced Motion (`prefers-reduced-motion: reduce`):** Set all `--dur-*` to `1ms` (never `0ms` so `transitionend`/`animationend` never stall), zero shifts, instant `jumpTo`, stop continuous pulses.
- **Hover Guard:** Wrap `:hover` styles in `@media (hover: hover) and (pointer: fine)`.

## 6. Globe → Basin Entry (MapLibre GL v5)
- Projection is a zoom expression: `vertical-perspective` (sphere) up to zoom 2.3, `mercator` from zoom 3.0 — scroll-zoom itself unrolls the globe into the tactical 2D map; zooming back out rolls it up again.
- `.map-stage[data-projection="globe" | "mercator"]` mirrors the current state with hysteresis: globe → 2D at zoom ≥ 2.35, 2D → globe below 2.3.
- Globe state: the dispatcher dock steps aside (`.shell.globe-view`, 240ms `cubic-bezier(0.16, 1, 0.3, 1)`) and is `inert`; the dock toggle / Ctrl+K / node click "peek" it back. It returns on descent.
- Descent hops: 520ms, `curve 1.25`, `speed 1.85`, smoothstep easing `t²(3−2t)` (no rubber-band tail); shortest-longitude rotation. Only the hero intro is slower (2.4s).
- Idle spin ~5°/s (one linear `easeTo` per 60° → zero per-frame React renders); stops instantly on pointer, wheel, touch, any key (incl. Ctrl+K) or focus; resumes after 7s idle. Off under reduced motion.
- Horizon label culling below zoom 3.6: `slant = dot(nodeNormal, cameraDir) > 0.18` and `√(importance·slant)·2^zoom·20 ≥ len·4.4`, importance = disruption risk; overlapping survivors yield to the riskier node.
- Basin beacons (circle layer, GPU `feature-state` hover) are the only interactive objects on the globe; click → `flyTo` region camera.
- Offline NASA Blue Marble raster lives in `frontend/public/map/tiles/bluemarble/{z}/{x}/{y}.webp` (served by the existing `/map` mount). The build sets `__BLUEMARBLE__` only when the pyramid exists, so a checkout without tiles never issues a 404.
- No political borders on the globe. No neon, no glow stacks inside the dispatcher dock.

## 7. Tactical Hybrid, River Contours & Transport Models
- Default basemap is **Hybrid** (`.map-stage[data-basemap]`), with a segmented `Гибрид / Схема` switch. The globe raster stays underneath at every zoom; basin satellite tiles cross-fade over it (`z6..z8` basins from map zoom 4.5, `z9..z10` river corridors from 7.5, `z11..z12` ports and shoals from 9.5). No blank-canvas flash.
- Imagery is deliberately muted (`raster-saturation: -0.25` light / `-0.32` dark); only data is bright. Hybrid switches rivers and routes to the `--map-hybrid-*` tokens in both themes.
- Target rivers: dark soft casing (`--map-hybrid-casing`) → faint glow → slim core, so the real channel stays comparable. The generalised coastline and context rivers fade out before z6.5.
- Place labels are MapLibre symbols rasterised locally from Inter (no glyph server) with halo and collision; a transparent mask keeps them out of the HTML node pills.
- Routes are thin and translucent. Motion is carried by canvas-drawn models: barge / lighter with wake, An-26 with a down-right shadow, winter-road tractor convoy. Constant screen speed (8–30 px/s), heading from the segment azimuth, hidden below z2.5, one static frame under reduced motion.
- Fleet mix: `Факт 2026` is aviation-heavy (7 aircraft, 2 barges, no lighterage); `План MILP` draws barges, lighterage and winter road, with aircraft scaled by plan / fact sorties. The season filter and non-flow layers thin the fleet accordingly.
