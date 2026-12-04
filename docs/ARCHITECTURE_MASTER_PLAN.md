# Мастер-план архитектуры «Северный завоз AI» (Команда #3 «АйТам»)

Сводный результат аудита **35 собственных проектов Игоря** (`Ai-b0ss`, `WIN-2LK6007IEBP`, Google Диск), паттернов **GoatWhistle** (`casechamp`, `neftecode`, `ostrovok`, `innoglobal`), регламента **Юрия Чайникова** и 4-поточного исследования открытого GitHub/веба (4 декабря 2026).

## 1. Переиспользование из готовых проектов Игоря (Reuse-First)

| Репозиторий Игоря | Что забираем напрямую в `severny-zavoz-ai` | Куда ложится |
| :--- | :--- | :--- |
| `Ai-b0ss/housedesign-v4-backend` (проект с Ромой) | Engine-agnostic HTTP/JSON контракт, `meta.assumptions[]`, `diff / applied_ops`, Dual-Gate (`Gate A: Tech Demo` vs `Gate B: Prod/Legal`), `amvera.yml` | `CONTRACT.md`, `docs/integration-contract.md`, `/export-contract` |
| `Ai-b0ss/digital-mechanic` (финалист ITAM) | `REQUIREMENT_MATRIX.md` (трассировка критерий → код → тест), модуль `economics/`, `RELEASE_CHECKLIST.md` | `docs/for-jury.md`, `docs/evidence.md`, экономика 2 сценариев |
| `Ai-b0ss/manufacturing-ai` | `reference_invariants.py` (автотест математических инвариантов), `START_DEMO.cmd` (1-клик запуск жюри) | `tests/test_invariants.py`, `Makefile` |
| `Ai-b0ss/traveltech-public` | Двойной контракт (Markdown + JSON Schema) и `ROUTE_GUARDS.json` | `docs/api/openapi.json`, `solver/models.py` |
| `Ai-b0ss/code-with-purpose-2-2026` | `.github/ISSUE_TEMPLATE/task.md` и аудит происхождения критериев | `.github/`, `docs/evidence.md` |

## 2. Целевая архитектура по 4 слоям (100-балльная рубрика)

### Слой A. Данные, ДЗЗ и прогноз (`ml/`, `data/` — Ярослав, 15 б. + доп. баллы ДЗЗ)
- **Источники (без платных ключей):**
  - `Open-Meteo Flood API` (GloFAS v4, `openmeteo-requests`, сдвиг `±0.1°` на створ, `timezone=GMT`) — сток 1984–2026 по Яне, Индигирке, Нижней Тунгуске.
  - `Open-Meteo Historical Weather` (ERA5-Land) — расчёт `FDD/TDD` и толщины льда по закону Стефана.
  - `NSIDC MASIE-NH` (`masie_4km_allyears_extent_sqkm.csv`) — морской лёд на подходах (море Лаптевых, Восточно-Сибирское, Карское) + валидация по ААНИИ.
  - **Козырь команды — ДЗЗ Эвенкии:** `pystac-client` + `planetary-computer` + `odc-stac` + `spyndex` (`MNDWI/NDWI/NDSI`) + `OmniCloudMask` (MIT) + `Sentinel-1 SAR RTC` (порог Оцу) → эффективная ширина русла `W_eff` на перекатах Нижней Тунгуски, где все 9 постов AllRivers в архиве с мая 2024.
- **Модели и честная валидация:**
  - `LightGBM` (квантили `p10/p50/p90` уровня/расхода) + `CatBoost` + изотоническая калибровка `P(срыва)`.
  - Строгий **Expanding Window Temporal Split по годам** (никакого random split!).
  - Метрики в `ml/artifacts/metrics_report.json`: **MAE, NSE (Нэш–Сатклифф), ROC-AUC, PR-AUC, Brier Score** против сезонного бейзлайна.

### Слой B. Детерминированный оптимизатор и объяснимость (`solver/`, `tests/` — Артём, 20 б.)
- **Движок:** **Time-Expanded Network (TEN)** в `networkx` (шаг 1 сут на навигацию + агрегированный узел зимника) → компиляция в **MILP на `highspy` (ERGO-Code/HiGHS)** с `random_seed=42`, время решения `< 1–2 сек`.
- **Жёсткая иерархия 411-ФЗ (вместо `INFEASIBLE`):**
  `C_river < C_expedite < C_lighterage (осадка <= 220 см) < C_winter_cat2 << C_airlift (14.5-30x) << M_shortfall_cat2 << M_shortfall_cat1`.
- **4 слоя объяснимости (`solver/explain.py`):**
  1. **Counterfactual Ablation** (4 быстрых пересчёта: `no_lighterage`, `no_expedite`, `no_winter_deferral`, `no_storm` → точная экономия в млн ₽ и спасённые рейсы Ан-26/Ми-8 по каждому рычагу).
  2. **Binding Constraints + Shadow Prices** (fixed-integer LP resolve в `highspy` → маржинальная цена переката Диринг-Аян / Сыпной Яр).
  3. **Причина активации авиамоста/дефицита** (глубина < 290 см / шторм 28–29.08 / «мёртвый зазор» 105–145 сут).
  4. **Трассировка каждой тонны** + автотесты инвариантов `tests/test_invariants.py`.

### Слой C. Геопространственный командный центр (`backend/`, `frontend/`, `scripts/` — Семён, 15 б.)
- **Карта (3-уровневая офлайн-броня):** **MapLibre GL JS** + локальный `style.json` + обрезанные через `mapshaper` GeoJSON-русла Яны, Индигирки, Нижней Тунгуски и перекатов (< 1 МБ, работает при выключенном Wi-Fi), плавный `map.flyTo()` при переключении `Якутия ↔ Эвенкия`.
- **Графики:** **Apache ECharts** (одна библиотека на всё):
  - Экран 1: Карта рисков + график уровня воды с `markLine` (290/220 см) и синхронный Гант окон навигации и «мёртвого зазора» (`echarts.connect`).
  - Экран 2: Ползунки корректировки + KPI-дельты + журнал объяснений + карточки counterfactual-экономии.
  - Экран 3: Ретроспектива 2026 «Как было» vs «Как было бы» (2 сценария) + **Waterfall-диаграмма экономии** + метки `FACT_2026 / MODEL / ASSUMPTION`.
  - Экран 4: Интерактивный контракт обмена (`OpenAPI` / `JSON Schema` / `CSV UTF-8 BOM` для штабов) + таблица **Shadow Mode**.
- **Скриншоты для питча:** встроенный `toolbox.saveAsImage` (2x PNG) + сборка офлайн-статики.

### Слой D. Контракты, Shadow Mode, экономика и питч (`docs/`, `pitch/` — Игорь, 50 б.)
- **Shadow Mode (ACL + Read-Only Sidecar):** чёткая граница доверия — нет ПДн (152-ФЗ), нет `write-back` во ФГИС, не требуется аттестация ФСТЭК № 17 на этапе пилота, понятный Evolution Path.
- **Стандарты обмена:** `OpenAPI 3.1`, `JSON Schema`, `GeoJSON (RFC 7946)`, `CSV UTF-8 BOM + datapackage.json`, `Idempotency-Key`, `RFC 9457`, `audit_log.jsonl`, теги `FACT_2026 / MODEL / ASSUMPTION`.
- **Экономика 2 сценариев:** декомпозиция `Delta_C = Delta_av + Delta_dem + Delta_fin - TCO` + таблица чувствительности ±20% + привязка к нацпроектам **«Эффективная транспортная система»** («Большой СМП» 109,1 млн т к 2030, ВВП, ЦТТ) и **«Экономика данных»**.
- **Защита:** 1 спикер (4:30 + 5:00 Q&A), PDF + 1 self-contained HTML, 4 экрана вместо живого демо, черновик v1 к Сб 13:00, отбой в 02:00.

## 3. Восстановленные скрытые требования (что теряют другие команды)
1. **Категории 411-ФЗ:** 1-я категория (жизнеобеспечение) не может вытесняться 2-й ни при каких условиях — проверяется автотестом инвариантов.
2. **Осадка порожнём (220 см) vs в грузу (290 см):** учитывается и на перекатах, и при порожнем возврате флота.
3. **«Мёртвый зазор» (105–145 сут):** объясняет, почему нельзя просто «довезти остаток 1-й категории зимником» — запас жизнеобеспечения должен лежать на берегу до ледостава.
4. **Архивные гидропосты Эвенкии:** не замалчиваем, а превращаем в главное технологическое преимущество через ДЗЗ Sentinel + Open-Meteo Flood.
5. **Офлайн-устойчивость и воспроизводимость:** `scripts/precompute.py` + `pytest -v` + зелёный CI.
