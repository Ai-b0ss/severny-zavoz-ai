# Северный завоз — Enterprise Arctic Dispatch Design System (`DESIGN.md`)

**Версия:** 2.1 (ГК Т1 · Globe UI v5) — рабочий стандарт навыка дизайна: `.interface-design/system.md`  
**Контур:** Федеральный закон № 411-ФЗ · Советчик диспетчера (Shadow Mode) · `OFFLINE_MODE=1`  
**Целевые экраны:** Проектор жюри (`1440×900` / `1920×1080`) и мобильный QR-экран (`390×844`) + печатный Паспорт решения (A4 Portrait)

---

## 1. Принципы визуальной иерархии (Anti-Clutter Rules)

Интерфейс спроектирован как корпоративный диспетчерский пульт уровня T1 (арктическая речная логистика, ПАО «ЛОРП» / АО «ЕРП» / штабы регионов):

1. **Правило 3-секундной считываемости (At-a-Glance Executive Scan):**
   - В шапке рабочей панели (`.dock-header`) всегда закреплена компактная строка ключевых показателей (`.exec-kpi-strip`): выполнение **Кат. 1 (411-ФЗ)**, **стоимость и экономия vs 2026**, **авиамост (рейсы)** и **мёртвый зазор / 0 посадок на мель**.
   - Навигация по 5 этапам конвейера (`Прогноз` → `411-ФЗ` → `Стресс-тест` → `2026` → `Контракт`) держится в **одной строке** с чётким индикатором активной вкладки (`border-block-end: 3px solid var(--accent-primary)`), без переноса на два ряда.
2. **Не более 3 уровней визуального веса в одной карточке:**
   - **Уровень 1 (Primary):** ключевая цифра KPI (`20px`, `font-weight: 600`, `tabular-nums`) или заголовок карточки (`14px`, `font-weight: 600`).
   - **Уровень 2 (Secondary):** семантический бейдж происхождения (`FACT_2026` / `MODEL` / `ASSUMPTION`), табличные значения, управляющие ползунки.
   - **Уровень 3 (Tertiary):** подписи-пояснения (`11.5px–12px`, `--text-muted`), технические примечания и методические сноски.
3. **Запрет визуального шума:**
   - Никаких декоративных градиентов, неона, тяжёлых теней внутри карточек или «коробок в коробках».
   - Сводные сетки KPI (`.kpi-grid`) и контрфактические карточки (`.cf-cards`) объединяются в единый контейнер с волосяными разделителями (`1px solid var(--hairline)`).
   - В одной карточке — не более **одной** акцентной кнопки (`.btn-primary`); вспомогательные действия используют нейтральный вариант (`.btn` / `.btn-xs`).
   - Вторичные технические детали (STAC ID, формулы, перечни допущений) визуально приглушены и не конкурируют с основными цифрами.

---

## 2. Цветовые токены и верификация контраста WCAG 2.1 AA

Поддерживаются две темы с мгновенным переключением (`:root[data-theme="light"]` и `:root[data-theme="dark"]`, CSS `color-scheme` + `<meta name="color-scheme" content="light dark">`):

- **Light (Daylight / Projector Clarity):** светлый арктический холст `#f4f7fa` + чисто-белые виджеты `#ffffff` с глубоким тёмно-синим шрифтом `#0f172a` для максимальной разборчивости на ярких конференц-проекторах.
- **Dark (Arctic Command Center):** глубокий полярно-ночной холст `#08111f` + приподнятые аналитические панели `#0f1c30` и вложенные полосы `#15253e` для длительной работы в диспетчерской.

### 2.1 Таблица верифицированного контраста (Light Theme — Projector)

| Токен / Пара | Foreground | Background | Контраст | Стандарт WCAG 2.1 |
| :--- | :---: | :---: | :---: | :--- |
| `--text-primary` / `--surface-raised` | `#0f172a` | `#ffffff` | **17.85 : 1** | AAA (≥ 7.0) |
| `--text-primary` / `--surface-paper` | `#0f172a` | `#f4f7fa` | **16.60 : 1** | AAA (≥ 7.0) |
| `--text-secondary` / `--surface-raised` | `#334155` | `#ffffff` | **10.35 : 1** | AAA (≥ 7.0) |
| `--text-secondary` / `--surface-subtle` | `#334155` | `#f4f7fb` | **9.64 : 1** | AAA (≥ 7.0) |
| `--text-muted` / `--surface-raised` | `#475569` | `#ffffff` | **7.58 : 1** | AAA (≥ 7.0) |
| `--text-muted` / `--surface-subtle` | `#475569` | `#f4f7fb` | **7.05 : 1** | AAA (≥ 7.0) |
| `--text-muted` / `--surface-subtle` | `#475569` | `#edf2f7` | **6.73 : 1** | AA (≥ 4.5) |
| `--accent-primary` / `--surface-raised` | `#0056b3` | `#ffffff` | **7.04 : 1** | AAA (≥ 7.0) |
| `--accent-primary` / `--accent-soft` | `#0056b3` | `#e6eef7` | **6.02 : 1** | AA (≥ 4.5) |
| `#ffffff` / `--accent-solid` (кнопки) | `#ffffff` | `#0056b3` | **7.04 : 1** | AAA (≥ 7.0) |
| `#ffffff` / `--accent-hover` | `#ffffff` | `#004494` | **9.31 : 1** | AAA (≥ 7.0) |
| `--status-success` / `--surface-raised` | `#0f6e43` | `#ffffff` | **6.30 : 1** | AA (≥ 4.5) |
| `--status-success` / `--status-success-soft` | `#0f6e43` | `#def5ed` | **5.52 : 1** | AA (≥ 4.5) |
| `--status-warning` / `--surface-raised` | `#92400e` | `#ffffff` | **7.09 : 1** | AAA (≥ 7.0) |
| `--status-warning` / `--status-warning-soft` | `#92400e` | `#fdeed3` | **6.19 : 1** | AA (≥ 4.5) |
| `--status-danger` / `--surface-raised` | `#be123c` | `#ffffff` | **6.29 : 1** | AA (≥ 4.5) |
| `--status-danger` / `--status-danger-soft` | `#be123c` | `#fce8ed` | **5.36 : 1** | AA (≥ 4.5) |
| `#ffffff` / `--status-danger-solid` | `#ffffff` | `#be123c` | **6.29 : 1** | AA (≥ 4.5) |
| `--arctic-cyan` / `--surface-raised` | `#0369a1` | `#ffffff` | **5.93 : 1** | AA (≥ 4.5) |
| `--arctic-cyan` / `--arctic-cyan-soft` | `#0369a1` | `#e0f2fe` | **5.17 : 1** | AA (≥ 4.5) |
| `--status-winter` / `--surface-raised` | `#1d4ed8` | `#ffffff` | **6.70 : 1** | AA (≥ 4.5) |
| `--status-sar` / `--surface-raised` | `#b83c0a` | `#ffffff` | **5.69 : 1** | AA (≥ 4.5) |
| `--border-strong` / `--surface-raised` (UI) | `#7c8ca1` | `#ffffff` | **3.43 : 1** | AA Non-Text (≥ 3.0) |

### 2.2 Таблица верифицированного контраста (Dark Theme — Command Center)

| Токен / Пара | Foreground | Background | Контраст | Стандарт WCAG 2.1 |
| :--- | :---: | :---: | :---: | :--- |
| `--text-primary` / `--surface-paper` | `#f1f5f9` | `#08111f` | **17.26 : 1** | AAA (≥ 7.0) |
| `--text-primary` / `--surface-raised` | `#f1f5f9` | `#0f1c30` | **15.60 : 1** | AAA (≥ 7.0) |
| `--text-secondary` / `--surface-raised` | `#cbd5e1` | `#0f1c30` | **11.51 : 1** | AAA (≥ 7.0) |
| `--text-secondary` / `--surface-subtle` | `#cbd5e1` | `#18243b` | **10.44 : 1** | AAA (≥ 7.0) |
| `--text-muted` / `--surface-raised` | `#94a3b8` | `#0f1c30` | **6.66 : 1** | AA (≥ 4.5) |
| `--text-muted` / `--surface-subtle` | `#94a3b8` | `#18243b` | **6.05 : 1** | AA (≥ 4.5) |
| `--accent-primary` / `--surface-raised` | `#38bdf8` | `#0f1c30` | **7.98 : 1** | AAA (≥ 7.0) |
| `--accent-primary` / `--surface-subtle` | `#38bdf8` | `#15253e` | **7.18 : 1** | AA (≥ 4.5) |
| `--accent-primary` / `--accent-soft` | `#60a5fa` | `#192b4d` | **5.53 : 1** | AA (≥ 4.5) |
| `#ffffff` / `--accent-solid` (кнопки) | `#ffffff` | `#1d6ce0` | **4.91 : 1** | AA (≥ 4.5) |
| `#ffffff` / `--accent-hover` | `#ffffff` | `#1657b8` | **6.80 : 1** | AA (≥ 4.5) |
| `--status-success` / `--surface-raised` | `#34d399` | `#0f1c30` | **8.89 : 1** | AAA (≥ 7.0) |
| `--status-success` / `--status-success-soft` | `#34d399` | `#12343a` | **6.92 : 1** | AA (≥ 4.5) |
| `--status-warning` / `--surface-raised` | `#fbbf24` | `#0f1c30` | **10.23 : 1** | AAA (≥ 7.0) |
| `--status-warning` / `--status-warning-soft` | `#fbbf24` | `#363028` | **7.81 : 1** | AAA (≥ 7.0) |
| `--status-danger` / `--surface-raised` | `#fb7185` | `#0f1c30` | **6.35 : 1** | AA (≥ 4.5) |
| `--status-danger` / `--status-danger-soft` | `#fb7185` | `#3b2136` | **5.36 : 1** | AA (≥ 4.5) |
| `#ffffff` / `--status-danger-solid` | `#ffffff` | `#be123c` | **6.29 : 1** | AA (≥ 4.5) |
| `--status-winter` / `--surface-raised` | `#60a5fa` | `#0f1c30` | **6.72 : 1** | AA (≥ 4.5) |
| `--status-sar` / `--surface-raised` | `#fb923c` | `#0f1c30` | **7.55 : 1** | AAA (≥ 7.0) |
| `--border-strong` / `--surface-raised` (UI) | `#5b708f` | `#0f1c30` | **3.38 : 1** | AA Non-Text (≥ 3.0) |

> **Ноль фиолетового (Правило №1 ГК Т1):** `--status-violet*` оставлены только как алиасы на `--arctic-cyan*`, чтобы не сломать селекторы. Зимник — стальной индиго `--status-winter`, Sentinel-1 SAR — радарный оранжевый `--status-sar` (карта и карточки). `--border-subtle`, `--surface-glass`, `--accent-soft` смешиваются через `color-mix(in oklab, …)`; `--border-strong` остаётся сплошным hex, чтобы держать порог 3:1.

> **WCAG 1.4.1 & Forced Colors Mode:** Ни один статус не кодируется исключительно цветом. Все бейджи, вкладки и алерты дополняются формой границы (`solid` / `dashed` / `dotted`), пиктограммами и текстовыми метками. Поддерживаются `@media (forced-colors: active)` (системные ключевые слова `Canvas`, `CanvasText`, `Highlight`) и `@media (prefers-contrast: more)`.

---

## 3. Типографика и табличные цифры (`tabular-nums`)

### 3.1 Локальные шрифты (100% Offline)
- **UI Sans (`--font-sans`):** `"Inter Variable", "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif` (пакет `@fontsource-variable/inter`).
- **Telemetry Mono (`--font-mono`):** `"JetBrains Mono Variable", "JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace` (пакет `@fontsource-variable/jetbrains-mono`).
- OpenType-настройки: `font-feature-settings: "cv02" 1, "cv03" 1, "cv04" 1, "cv11" 1` для чётких цифр `1`, `4`, `6`, `9` и кириллицы.

### 3.2 Шкала размеров

| Роль | Размер / Интерлиньяж | Начертание | Применение |
| :--- | :---: | :---: | :--- |
| Region Header (`.dock-region-title`) | `15px / 20px` | `600` | Название активного бассейна (`text-wrap: balance`) |
| Primary KPI (`.kpi-value`) | `20px / 24px` (`17px` mobile) | `600` | Млн ₽, %, сут, тонны (`tabular-nums`) |
| Executive Strip KPI (`.exec-kpi-val`) | `14px / 18px` | `600` | Закреплённая строка сводки в шапке (`tabular-nums`) |
| Card Title (`.card-title`) | `14px / 20px` | `600` | Заголовок аналитического блока (`text-wrap: balance`) |
| Body / Table (`.data-table`, `body`) | `13px / 18px` (`12px` tables) | `400–500` | Журнал решений, таблицы сравнения |
| Subtext / Meta (`.card-sub`, `.meta-line`) | `11.5px–12px / 16px` | `400` | Пояснения, единицы измерения, диапазоны |
| Provenance / Chip (`.badge`) | `10.5px–11.5px / 14px` | `600` | `FACT_2026`, `MODEL`, `ASSUMPTION`, `SAR`, `STAC` |

### 3.3 Обязательное правило табличных цифр
Все числовые значения — **рубли (`млн ₽`, `₽/см`)**, **тонны (`т`, `тыс. т`)**, **глубины и осадки (`см`)**, **ширина русла (`м`, `км²`)**, **проценты (`%`)**, **даты и интервалы (`сут`, `DD.MM.YYYY`)**, **дельты (`+` / `−`)** — обязаны иметь `font-variant-numeric: tabular-nums` через классы `.tabular-nums`, `.num`, `.mono`, `.kpi-value`, `.exec-kpi-val`, `.data-table td/th` и `.sentinel-delta-val`.

Локализация чисел: русский формат (`Intl.NumberFormat("ru-RU")` — пробел-разделитель тысяч, десятичная запятая `12,4 млн ₽`, типографский минус `−30 см`).

---

## 4. Сетка отступов, скругления и слои (4px / 8px Grid)

### 4.1 Шкала отступов (`tokens.css`)
- `--space-1: 4px` — микрозазор между иконкой и текстом, тегами в ряду
- `--space-2: 8px` — базовый зазор внутри toolbar, чипов, ячеек компактных сеток
- `--space-3: 12px` — интервал между карточками в `.dock-scroll`, внутренний padding компактных блоков
- `--space-4: 16px` — горизонтальные поля панели и стандартный padding карточек (`.card`)
- `--space-5: 20px` — нижний воздух скролл-области и отступы модальных окон
- `--space-6: 24px` — межсекционные отступы в печатной форме A4

### 4.2 Радиусы и возвышение (Elevation)
- `--radius-xs: 2px` (прогресс-бары, диаграммы Ганта)
- `--radius-sm: 4px` (кнопки `btn-xs`, сегментные переключатели, бейджи)
- `--radius-md: 6px` (кнопки `.btn`, вложенные панели, поля ввода)
- `--radius-lg: 8px` / `--radius-widget: 8px` (карточки `.card`, `.kpi-grid`, плавающие панели на карте, модальные окна)
- `--radius-pill: 9999px` (индикаторы-точки, маркеры-пилюли)
- **Elevation:**
  - Карточки в доке: плоские (`border: 1px solid var(--border-subtle)`, `box-shadow: var(--shadow-raised)` — минимальный шум).
  - Плавающие элементы на карте (`.glass-pill`, `.segmented-glass`, `.season-scrubber`, `.icon-btn`): `var(--shadow-float)` + `1px solid var(--border-subtle)`.

---

## 5. Семантика бейджей происхождения данных (Provenance)

Чтобы жюри и диспетчер за доли секунды отличали **подтверждённый факт** от **модельного расчёта** и **тарифного допущения** (включая дальтонизм и ч/б печать — WCAG 1.4.1):

| Класс | Смысл | Визуальное кодирование (форма + цвет) |
| :--- | :--- | :--- |
| `.badge-FACT_2026`, `.badge-FACT_SENTINEL2_STAC`, `.prov-fact` | Подтверждённые замеры 2026: гидропосты, архивные данные завоза, снимки ESA Copernicus Sentinel-2 L2A / Sentinel-1 SAR | Изумрудный tint (`--status-success-soft`), текст `--status-success`, **сплошная (`solid`)** рамка `1px`, сплошная точка-маркер |
| `.badge-MODEL`, `.prov-model` | Прогноз ML v3 (глубины `p01–p10, p50`) или оптимальный план солвера **HiGHS LP** | Кобальтовый tint (`--accent-soft`), текст `--accent-primary`, **штриховая (`dashed`)** рамка `1px`, полый кольцевой маркер |
| `.badge-ASSUMPTION`, `.prov-assumption` | Нормативные и тарифные допущения (ставки простоя, УКЦ +15 см, тарифные шоки) | Янтарный tint (`--status-warning-soft`), текст `--status-warning`, **точечная (`dotted`)** рамка `1px` |
| `.badge-dzz`, `.badge-sar`, `.prov-sar` | Спутниковый контур ДЗЗ (`Sentinel-2 MNDWI` / всепогодный радар `Sentinel-1 SAR RTC C-band`) | Радарный оранжевый tint (`--status-sar-soft`), текст `--status-sar`, сплошная рамка `1px` — тот же цвет, что у SAR-полигонов на карте |
| `.badge-CRITICAL` / `.badge-danger` | Критический риск, нарушение контракта, блокировка осадки | Малиновый tint (`--status-danger-soft`), текст `--status-danger`, сплошная рамка `1px` |

---

## 6. Контракт переиспользуемых CSS-утилит и состояний

| Категория | Классы | Назначение |
| :--- | :--- | :--- |
| **Числа** | `.tabular-nums`, `.num`, `.mono`, `.num-col` | Гарантированный `font-variant-numeric: tabular-nums` и выравнивание по правому краю в таблицах |
| **Executive Shell** | `.exec-kpi-strip`, `.exec-kpi-cell`, `.exec-kpi-label`, `.exec-kpi-val`, `.exec-kpi-sub` | Постоянная 4-ячеечная полоса ключевых показателей в `.dock-header` |
| **Состояния** | `.state-loading`, `.panel-skeleton`, `.state-empty`, `.state-error`, `.panel-error` | Нераздражающие скелетоны, пустые состояния с подсказкой и fail-closed ошибки с кнопкой повтора |
| **Sentinel ДЗЗ (CSS-утилиты)** | `.sentinel-sar-box`, `.sentinel-sar-head`, `.sentinel-sar-grid`, `.sentinel-sar-cell` *(legacy wipe-утилиты в `app.css`)* | Блок кросс-валидации Sentinel-1 SAR и оформление слоя **«Отмели ДЗЗ»** (в Штабе v8 смонтирован слой отмелей на карте; сравнительные PNG доступны через `/api/sentinel/{id}/image`) |
| **LP Proof** | `.solver-integrity-strip`, `.proof-row-btn`, `.proof-reason-drawer`, `.shoal-dual-callout` | Лента целостности солвера, адаптивная таблица отклонённых мер (2 колонки на `<=520px`), теневые цены |
| **Drop-in Modal** | `.dropin-modal`, `.dropin-modal-body`, `.dropin-upload-zone.drag-over` | Адаптивный диалог загрузки 3-го/4-го региона с `overscroll-behavior: contain` |

---

## 7. Адаптивная раскладка: Проектор (`1440×900`) и Мобильный QR (`390×844`)

### 7.1 Desktop / Projector (`1440×900` и `1920×1080`)
- Двухколоночный полноэкранный shell: `grid-template-columns: minmax(0, 1fr) var(--dock-width)` (на `<=1440px` док ограничен `min(var(--dock-width, 500px), 480px)`, оставляя `>=960px` карте).
- Карта: единая компактная верхняя панель (`.map-topbar`: бренд + переключатель регионов + режим карты), правая вертикальная панель инструментов (`.map-controls-tr`: тема, свернуть панель, +, −, 2D/3D, сброс), нижняя панель (`.map-bottom-bar`: сворачиваемая легенда + сезонный скраббер).
- Панель аналитики (`.panel-dock`): фиксированная шапка (название региона + план + `Ctrl+K` + `.exec-kpi-strip` + 5 вкладок в один ряд) и вертикально прокручиваемая рабочая область (`.dock-scroll`).

### 7.2 Mobile / Judge's QR Phone (`390×844`, breakpoint `<= 960px` и `<= 640px`)
- **Zero Horizontal Overflow:** строгое соблюдение `document.documentElement.scrollWidth <= window.innerWidth` на всех 5 вкладках, всех регионах и в модальных окнах (`.card`, `.kpi-grid`, `.decision-proof-stack`, `.passport-wrapper` ограничены `min-width: 0; max-width: 100%`; широкие таблицы прокручиваются внутри собственного контейнера `.table-wrap` с `tabindex="0"` и `role="region"`).
- **Вертикальный сплит:** `grid-template-columns: 1fr; grid-template-rows: 38dvh minmax(0, 1fr);` (на `<=640px`) — карта компактна и чиста, 62% экрана отдано читаемой аналитике.
- **Чистая карта на мобильном:** `.season-scrubber` и `.map-legend-wrap` скрыты на узком мобильном экране; второстепенные кнопки карты (2D/3D, сброс) скрыты на `<=640px`, оставляя 4 крупные кнопки (`>=44px` hit-зона: тема, панель, +, −). Верхняя панель `.map-topbar` компактно переносится с отступом справа от кнопок управления, без наездов и обрезаний.
- **Сенсорные цели `>= 44×44px`:** через `@media (pointer: coarse)` и `@media (max-width: 640px)` устанавливается `--target-size: 44px` для вкладок, кнопок, переключателей, закрытия модальных окон и элементов управления картой (визуально компактные иконки расширяют hit-область через `::after`).
- **Адаптивные карточки на `<=520px`:**
  - `.dock-tabs`: все 5 вкладок помещаются в одну строку без обрезания на `390px` (с `min-block-size: 44px` и резервным `overflow-x: auto` для `320px`).
  - `.exec-kpi-strip`: сетка `2×2` с чёткими `tabular-nums`.
  - `.sim-grid`, `.stress-sliders-grid`, `.sentinel-scenes-grid`, `.passport-mini-wallets`: перестроение в 1 колонку для удобного управления пальцем.
  - `.proof-row-btn`: 2-колоночный компактный макет со скрытым `.proof-table thead`.
  - Модальные окна (`.dropin-modal`, `.quickjump-modal`, `.sentinel-lightbox`): `width: calc(100vw - 24px); max-height: calc(100dvh - 24px);` с `env(safe-area-inset-*)` и `overscroll-behavior: contain`.

---

## 8. Контракт 100% офлайн-автономности (`OFFLINE_MODE=1`)

- **Ноль внешних запросов:** запрещены любые внешние CDN (сторонние шрифтовые хостинги, внешние JS/CSS CDN и внешние картографические тайл-серверы).
- **Шрифты:** локальные WOFF2 бандлы `@fontsource-variable/inter` и `@fontsource-variable/jetbrains-mono` в `frontend/static_app/assets/`.
- **Карта:** локальные GeoJSON-слои `/map/arctic_land.geojson`, `/map/arctic_admin1.geojson`, `/map/rivers_context.geojson`, `/map/rivers_target.geojson`, `/map/corridors.geojson` + динамический `/api/regions/{id}/geo` + встроенный SVG-фолбэк при отсутствии WebGL.
- **Спутниковые тайлы бассейнов («Тактический гибрид»):** `/map/tiles/sat_basins/{z}/{x}/{y}.webp` + `manifest.json` (z6..z12), собираются `scripts/build_basin_satellite_tiles.py`; протокол `offline-sat` не запрашивает тайлы вне покрытия. Источник: Sentinel-2 cloudless 2016 © EOX IT Services GmbH (modified Copernicus Sentinel data 2016 & 2017), **CC BY 4.0** — подпись на карте обязательна.
- **Русла целевых рек:** `rivers_target.geojson` собирается `scripts/refine_target_rivers.py` из © OpenStreetMap contributors (**ODbL**) — подпись на карте обязательна.
- **ДЗЗ-снимки:** локальный PNG-артефакт `/api/sentinel/{region_id}/image` с клиентской обрезкой 3 пиксельно-выровненных панелей на `<canvas>`.
- **Motion safety:** полное соблюдение `@media (prefers-reduced-motion: reduce)` (мгновенный переход камеры, отключённые анимации переходов темы и скелетонов).

---

## 9. Спецификация печатного Паспорта решения 411-ФЗ (A4 Portrait)

Печатная форма `.dispatch-passport-sheet` скрыта на экране (`display: none`) и автоматически изолируется в `@media print` при активном `:root[data-print="dispatch-passport"]` **или** при открытой вкладке «Контракт» (`:root:has(.dispatch-passport-sheet)`):

- **Страница:** `@page { size: A4 portrait; margin: 12mm; }`, принудительный светлый высококонтрастный профиль (`#ffffff` фон, `#0f172a` основной текст, `print-color-adjust: exact`).
- **Изоляция:** в печати полностью скрываются `.map-stage`, `.dock-header`, `.panel-resizer`, `.modal-backdrop`, `.dropin-toast`, `.passport-preview-card` и прочие экранные карточки.
- **Структура листа A4:**
  1. Шапка с номером контракта, SHA-256 прекомпьюта, активным сценарием, UTC-меткой и штампом Shadow Mode (`fgis_write_back = FALSE · ПДн 152-ФЗ = 0`).
  2. Блок двух кошельков (`.passport-a4-wallets`, `break-inside: avoid`): Кошелёк 1 (Перевозчик) и Кошелёк 2 (Региональный бюджет 411-ФЗ).
  3. Секция верификации **HiGHS LP** (статус `OPTIMAL`, `0 посадок на мель`, `MandateGuard: PASS`, теневая цена переката `₽/см`, отклонённые более дешёвые меры).
  4. Таблица рекомендованных мер и статусов HITL (`.passport-a4-table`, `tabular-nums`, `thead { display: table-header-group; }`, `tr { break-inside: avoid; }`).
  5. Нижний колонтитул с метриками Holdout 2026 и легендой происхождения данных (`FACT_2026`, `FACT_SENTINEL2_STAC`, `MODEL`, `ASSUMPTION`).
