# CONTRACT.md — Открытый контракт данных и REST API (схема `2.0.0`, ядро ML v3 + HiGHS LP)

> **Статус:** синхронизировано с `solver/models.py`, `backend/main.py`, `backend/ops/router.py` и автогенерируемой спецификацией [`docs/api/openapi.json`](docs/api/openapi.json) (`OpenAPI 3.1`, `52` пути / `55` операций, `0` пустых схем, `contract_version = 2.0.0`).  
> **Архитектурное позиционирование:** **внешняя оболочка, органично дополняющая существующую ФГИС «Северный завоз»** в **режиме параллельного расчёта (советчик диспетчера / Shadow Mode)** без прямой записи во ФГИС (`fgis_write_back = false`) и без обработки персональных данных (`pdn_152fz_processed = false`, 152-ФЗ).

---

## 1. Маркировка происхождения данных (`provenance`)

Каждый ключевой показатель в REST-ответах, CSV-выгрузках, UI и презентации несёт явный тег достоверности:

| Тег | Значение | Примеры |
| :--- | :--- | :--- |
| `FACT_2026` | Подтверждённый факт 2026 года с первоисточником ([`docs/evidence.md`](docs/evidence.md)) | Путевые бюллетени РЕЧ-22 «север» АЛБВВП (`data/inputs/lena_bulletins/`); 57 аварийных авиарейсов / 225 т / ~142,5 млн ₽ в Эвенкии; Яна 107/148 тыс. т (72%), Индигирка 36/51 тыс. т (71%, ТЭР 61,3%); шторм 28–29.08.2026 (42 м/с) |
| `FACT_SENTINEL2_STAC` / `FACT_SENTINEL1_SAR` | Объективное спутниковое измерение ДЗЗ (Copernicus / Planetary Computer STAC) | Sentinel-2B L2A (`47WNM`, п. Тура, `11.06` vs `28.07.2026`): площадь воды **−24,78%** (`23,52 → 17,69 км²`, нетто `5,83 км²`), ширина фарватера по `1 444` створам **−25,91%** (`398,4 → 295,2 м`), валовые отмели **6,10 км²**; радар Sentinel-1 SAR RTC сквозь облачность 82–92% |
| `MODEL` | Выход квантильной ML v3-модели (`ml/`), вероятностного ледостава (`ml/ice_model.py`) или единого HiGHS LP-солвера (`solver/`) | Прогноз глубин `p01/p02/p05/p10/p50` на `1–14` сут, иерархическая причинная калибровка `quantile_calibration`, вероятностный ледостав `ice_closure_curve`, план LP (вкл. `PARTIAL_LOAD` и `DEFERRED`), LP-теневые цены, 4 контрфактуала, 2D-чувствительность, ветровой сгон и ретроспектива К1/К2 |
| `ASSUMPTION` | Явное параметрическое допущение ([`docs/limitations.md`](docs/limitations.md)) | Себестоимость простоя судна (ЛОРП `247 тыс. ₽/сут`, ЕРП `210 тыс. ₽/сут`), тарифная сетка модальностей (`18,9–28,8×` авиа/река), смета TCO (`10,0 млн ₽`, стресс `12,0 млн ₽`), синтетическая глубина Эвенкии по GloFAS, сценарная узловая разбивка спроса |

---

## 2. Таблица потоков «Вход / Выход» (состав, формат, периодичность)

| Поток | Состав полей | Формат / стандарт | Периодичность | Источник / Получатель |
| :--- | :--- | :--- | :--- | :--- |
| **Вход 1. Гидрометеорология (28 створов)** | Суточный сток GloFAS v4, температура (FDD/TDD), осадки, снег и ветер `1996–2026` | `CSV` + `manifest.json` (`data/inputs/points/`, `data/raw_cache/`) | Ежедневно 06:00 UTC | Open-Meteo Flood & Archive API (открытые данные) |
| **Вход 2. Путевые бюллетени РЕЧ-22** | Фактические глубины (`exact` и цензурированные `>N см`), уровни, официальные декадные прогнозы и ветер на барах | `CSV` (`data/inputs/lena_bulletins/`) | Ежедневно в навигацию | ФБУ «АЛБВВП» (открытые сводки РЕЧ-22 «север») |
| **Вход 3. Спутниковый ДЗЗ (Sentinel-2 / Sentinel-1 SAR)** | Сцены Sentinel-2B L2A (`47WNM`), маска MNDWI + SCL + `common_valid`, 1 444 створа, отмели `6,10 км²` + всепогодный Sentinel-1 SAR RTC | `STAC JSON` + `GeoJSON` + `PNG` (`data/sentinel_evenkia_2026.json`) | Каждые 5–10 сут (opt-in `apply_dzz_assimilation`) | Copernicus / Microsoft Planetary Computer STAC |
| **Вход 4. Конфиг региона, план 411-ФЗ и флот** | Узлы, сегменты маршрута (`route[]`), спрос по кат. 1–2 (411-ФЗ), флот (осадки, UKC +15 см, TPC, даты готовности), тарифы | `JSON` (`data/regions_2026.json`, 0 ПДн) | При старте сезона + по изменению графика | Диспетчерская ПАО «ЛОРП» / АО «ЕРП», поставщики ТЭР, ЕМО «Росатом Арктика», РЖД |
| **Выход 1. Прогноз глубин и льда (1–14 сут)** | Ежедневные квантили `p01 ≤ p02 ≤ p05 ≤ p10 ≤ p50` (`p90 = null`), `quantile_calibration`, якорь `FACT_2026`/`ASSUMPTION`, вероятностный ледостав `ice_closure_prob/curve`, метрики `metrics_report.json` / `serving_eval_2026.json` | REST `JSON` (`OpenAPI 3.1`), `GeoJSON (RFC 7946)` | Ежедневно + по запросу | Главный диспетчер (Геоинформационный центр / Оперативный штаб → ML-прогнозы) |
| **Выход 2. План HiGHS LP и доказательство решений** | Меры (`ACCELERATE_RIVER`, `PARTIAL_LOAD`, `LIGHTERAGE`, `REALLOCATE_VESSEL`, `WINTER_ROAD`, `AVIATION_LAST_RESORT`, `DEFERRED`, `UNMET_DEMAND`), `passage_checks`, `explain_basis`, LP-теневые цены, `rejected_measures[]`, относительные `±20%` шоки, 4 контрфактуала, ветровой/негидрологический стресс-тест | REST `JSON` (`POST /api/regions/{id}/reroute`, `POST /api/regions/{id}/pareto`, `POST /api/stress-test`, `POST /api/whatif-agent`, `POST /api/regions/{id}/counterfactuals`, `GET /api/regions/{id}/sensitivity`) | По триггеру **`P(disruption) >= 0.45`** или вручную | Главный диспетчер флота (Оперативный штаб → Оптимизация / Ретроспектива) |
| **Выход 3. Внешний пакет обмена и Паспорт 411-ФЗ** | Валидируемый JSON-пакет с тегами `provenance`, таблица мер для Excel/штаба (12 колонок), печатный A4 «Паспорт штабного решения 411-ФЗ» с SHA-256 | `JSON Schema 2020-12`, `CSV UTF-8 BOM` (`datapackage.json`), A4 Print/PDF | По триггеру риска / еженедельная сводка | Региональный координатор 411-ФЗ / внешняя шина без write-back во ФГИС (Оптимизация / Журнал действий) |

---

## 3. Прогноз ML v3, иерархическая калибровка и единые правила сценариев

- **Горизонт прогноза:** строго **1–14 суток** (`early_warning_days: 3..14`, `primary_horizon_days = 14`). Декадный (15–60 сут), сезонный и 21-суточный слои полностью удалены из прогноза, солвера, API и интерфейса.
- **Порядок квантилей и калибровка:** `p01 ≤ p02 ≤ p05 ≤ p10 ≤ p50` (`p90` не прогнозируется и может быть `null`). Нижние квантили `p01–p10` калибруются по каждому участку строго по прошлым данным: двусторонний взвешенный сдвиг ошибок «факт − квантиль» (полураспад веса `30` сут) с разбиением по участку, классу стартовой глубины (свежий замер, перенесённый замер, расчёт), фазе гидрографа (кроме баров) и горизонту (`1–3`, `4–7`, `8–14` сут); на холодном старте (<15 дней замеров) используется ближайший уровень иерархии (`quantile_calibration`: `segment`, `cold_start_pool`, `none`).
- **Порог триггера эскалации:** `disruption_probability >= 0.45` (синхронизировано между `ml/`, `backend/main.py`, `docs/integration-contract.md` и UI).
- **Единый рабочий сценарий и причинный квантиль Ньюсвендора ($\tau^*$):**

| Внутренний API-ключ (`scenario` / `compare-2026`) | `early_warning_days` | Отображение в UI и экономике (`scenario_label_ru`) | Происхождение (`provenance`) |
| :--- | :---: | :--- | :---: |
| `status_quo_2026` | — | **«Статус-кво 2026»** — та же ежедневная симуляция LP без прогноза глубины (инерция «глубина как сегодня») | `MODEL` |
| `baseline` (`baseline_scenario`) | `14` | **«Осторожный (14 сут)»** — ежедневная причинная симуляция ML v3 с квантилем риска Ньюсвендора $\tau^* = \mathrm{clip}(c_u / (3c_u + c_{\text{dem}}), 0.10, 0.35)$ (`0,3218` Якутия, `0,2576` Эвенкия) поверх откалиброванных `p01–p10` и `p50` | `MODEL` |
| Стресс-тест (`−20%` эффекта / `+20%` TCO) | `14` | **«Стресс (−20% эффекта, TCO 12,0 млн ₽)»** — консервативная экономическая проверка в контуре `≤ 14 суток` | `MODEL / ASSUMPTION` |
| Ветровой и негидрологический стресс (`POST /api/stress-test`) | `14` | Сгонный ветер на барах (Яна/Индигирка до `120 см`, 0 см для внутренних рек), дефицит топлива (`0–60%`), поломки судов (`0–10`) | `MODEL` |

- **Разграничение разового плана и ежедневной ретроспективы:**
  - В разовом плане (`POST /reroute`, `explain_basis = decision_point_plan`) проход внутри 14-суточного горизонта проверяется по откалиброванному `p10` (остаточный риск учитывается в цене как ожидаемый простой), а перенос партии за горизонт 14 сут маркируется мерой **`DEFERRED`** («Отложено»).
  - В ежедневной ретроспективе (`solver/rolling.py`, `compare-2026`) `allow_defer = False`, каждый день решается LP с причинным квантилем $\tau^*$, а фактический проход проверяется по реальной глубине на дату (`FACT_2026` РЕЧ-22 в Якутии, синтетика GloFAS в Эвенкии).

---

## 4. Каталог базовых REST API (`backend/main.py`)

Ниже перечислены базовые и аналитические маршруты (`33` пути; доменные маршруты Оперативного штаба Sprint 4B — еще `19` путей — вынесены в §6; всего в `docs/api/openapi.json` — **`52` пути / `55` HTTP-операций**).

| Метод и путь | Назначение | Ключевые поля / коды |
| :--- | :--- | :--- |
| `GET /api/health` | Статус сервиса, число регионов, готовность Ops БД (`ops_storage_ready`), SHA-256 предрасчёта | `status`, `regions_loaded`, `ops_storage_ready`, `precomputed_sha256` (HTTP `200`/`503`) |
| `GET /api/provenance` | Справочник тегов достоверности (`FACT_2026`, `FACT_SENTINEL2_STAC`, `FACT_SENTINEL1_SAR`, `MODEL`, `ASSUMPTION`) | Словарь описаний и метаданных источников |
| `GET /api/regions` | Реестр подключённых субъектов РФ без хардкода | `region_id`, `region_name`, `sentinel_available`, `total_arctic_fleet_vessels`, `affected_vessels_count` |
| `GET /api/regions/{region_id}/geo` | Геометрия коридоров, узлов и перекатов | `GeoJSON FeatureCollection (RFC 7946)` (HTTP `404` для неизвестного ID) |
| `GET /api/regions/{region_id}/forecast` | ML v3 прогноз (`1–14` сут, `p01–p10, p50`, `quantile_calibration`), вероятностный ледостав `ice_model` | Query `water_drop_cm`, `as_of_date`, `season`; `days[]`, `route[]`, `freeze_up_forecast`, `ice_closure_curve`, `metrics` (opt-in ДЗЗ-ассимиляция `apply_dzz_assimilation` доступна в ML Python API) |
| `GET /api/regions/{region_id}/forecast-scrubber` | Предрасчитанная шкала прогнозов на сезон `2026-06-01 .. 2026-10-15` для таймлайна карты | `dates[]`, `as_of_date`, `nodes{}` (`data/forecast_scrubber_2026.json`) |
| `GET /api/plan/{region_id}` | Предрасчитанный базовый план региона на дату решения | `summary`, `actions[]`, `passage_checks` |
| `POST /api/regions/{region_id}/reroute` | Разовый 14-суточный план HiGHS LP с проверкой осадки + UKC `15 см`, `PARTIAL_LOAD`, `DEFERRED`, ветровым сгоном, негидрологическими факторами и целями `objective` | `scenario_label_ru`, `explain_basis`, `summary` (`deferred_tons`, `cat1_timely_pre_freeze_pct`), `passage_checks`, `shadow_prices[]`, `rejected_measures[]`, `robustness` (`±20%`) |
| `POST /api/stress-test` *(+ алиас `POST /api/regions/{region_id}/stress-test`)* | Интерактивный стресс-тест по `region_id` (в JSON-теле или в пути): сдвиг глубины, ледостава, тарифов, ветровой сгон на барах (`wind_speed_ms`, `wind_direction_deg`), дефицит топлива (`fuel_shortage_pct`), поломки судов (`vessel_breakdown_count`) | `max_wind_setdown_cm`, `water_fleet_capacity_factor`, `motorized_fuel_capacity_factor`, `deferred_tons`, `shoal_profile[]`, `status_badge` |
| `POST /api/whatif-agent` | Нейросимволический What-If советчик (LLM tool calling или 100% офлайн детерминированный NLU при `OFFLINE_MODE=1` → строго HiGHS LP, fail-closed отказ на ФГИС write-back) | `status`, `selected_tool`, `parsed_params`, `coe_verified`, `fgis_write_back = false` |
| `GET` / `POST /api/mcp` | Встроенный stateless MCP JSON-RPC 2.0 сервер (5 read-only аналитических инструментов поверх прогноза и LP) | `protocol`, `tools_count = 5`, `jsonrpc`, `result` / `error` (`-32602` на `NaN`/`Inf`), `fgis_write_back = false` |
| `POST /api/regions/{region_id}/pareto` | Парето-фронт стратегий (`portfolio_mode = legacy_scenarios \| objectives`) | `strategies[]`, `recommended_strategy_id`, `compute_ms`, `fgis_write_back = false` |
| `POST /api/regions/{region_id}/hitl/quote` · `/commit` · `GET /hitl/journal` | Двухшаговый LATCH-протокол подтверждения решений диспетчером (`plan_sha256`, `Red-Confirm` гейт, журнал в PostgreSQL) | `quote_id`, `plan_sha256`, `red_gate_required`, `commit_id`, `entries[]` |
| `POST /api/regions/{region_id}/counterfactuals` | Контрфактуальный расчёт вклада 4 рычагов (`no_lighterage`, `no_expedite`, `no_winter_deferral`, `no_storm`) для разового плана на дату решения | Дельта стоимости, авиарейсов и недовоза при сохранении баланса масс |
| `GET /api/regions/{region_id}/compare-2026` | Причинная 14-суточная ретроспектива 2026: **Статус-кво 2026** vs **ML v3 + Ньюсвендор $\tau^*$** (и справочный `as_was_2026`) | `primary_horizon_days = 14`, `rolling_risk_quantile`, `status_quo_2026`, `baseline_scenario`, `scenario_runs`, `deltas`, `rolling_days`, `failed_trips` |
| `GET /api/regions/{region_id}/sensitivity` | 2D-матрица чувствительности **Прогноз → Солвер** (`water_drop_cm × early_warning_days`, `p50 = 7,47–11,82 мс`) и асимметрия ошибки прогноза (`−45..+30 см`) | `grid[]`, `forecast_bias_sensitivity[]`, `latency_p50_ms`, `latency_p95_ms` |
| `POST /api/simulate-region` | Сквозной расчёт произвольного 3-го невиданного региона без правки кода (прогноз + LP + контрфактуалы) | Произвольный JSON-конфиг региона → `forecast`, `reroute`, `counterfactuals` (HTTP `422` на невалидную схему) |
| `GET /api/regions/template/kolyma_2026` · `POST /api/regions/drop-in` · `DELETE /api/regions/drop-in/{region_id}` | Динамическое подключение/удаление нового арктического бассейна (эталон `kolyma_2026`) без правки кода | Полный JSON-шаблон, загрузка в реестр в рантайме, валидация `NaN`/`Inf` |
| `GET /api/regions/{region_id}/export-contract` | Полный внешний JSON-контракт обмена в режиме параллельного расчёта | `fgis_write_back = false`, `pdn_152fz_processed = false`, `shadow_prices`, `rejected_measures`, `robustness`, `SHADOW_MODE_ROADMAP` |
| `GET /api/regions/{region_id}/export-csv` | Штабная таблица мер корректировки для Excel | 12 колонок, `CSV UTF-8 BOM`, схема [`docs/contracts/datapackage.json`](docs/contracts/datapackage.json) |
| `POST /api/validate-contract` | Fail-closed валидатор контракта (типы, границы, ИБ-флаги, `groundings_count == 0`, `mandate_guard_passed`, `provenance`) | `valid`, `errors[]` (блокирует `fgis_write_back=true`, `pdn_152fz_processed=true`, провал `MandateGuard`) |
| `GET /api/sentinel/{region_id}` · `/image` · `/shoals` *(+ legacy `/api/sentinel/evenkia_2026{,/image}`)* | Артефакты ДЗЗ: HTTP `200` для Эвенкии (`Sentinel-2B L2A` `47WNM` + `Sentinel-1 SAR`) и Якутии (`Sentinel-1 SAR RTC`, 25 отмелей `6,64 км²`), HTTP `404` для неизвестных/неподключённых регионов; PNG-снимки и полигоны отмелей | `high_water`, `low_water`, `delta` (`−24,78%` / `−25,91%` / `6,10 км²` валовых отмелей при `5,83 км²` нетто), `sar_radar`, `FACT_SENTINEL2_STAC` / `FACT_SENTINEL1_SAR` |
| `GET /api/regions/{region_id}/shoals-sar` | Всепогодные полигоны отмелей радара Sentinel-1 SAR RTC (`RFC 7946 GeoJSON`, пустой фолбэк `available=false` для новых регионов) | `FeatureCollection`, `FACT_SENTINEL1_SAR` (`13` полигонов Эвенкия / `25` полигонов Якутия) |
| `GET /` | Офлайн React 19 SPA (`frontend/static_app/`) — Геоинформационный центр + Оперативный штаб | 0 внешних CDN URL |

---

## 5. Связанные артефакты контракта

- Машиночитаемая спецификация: [`docs/api/openapi.json`](docs/api/openapi.json)
- JSON Schema экспорта: [`docs/contracts/reroute_export.schema.json`](docs/contracts/reroute_export.schema.json)
- Frictionless Data Package для CSV: [`docs/contracts/datapackage.json`](docs/contracts/datapackage.json)
- Эталонные CSV-выгрузки (живой HiGHS LP): [`docs/contracts/sample_export_yakutia.csv`](docs/contracts/sample_export_yakutia.csv), [`docs/contracts/sample_export_evenkia.csv`](docs/contracts/sample_export_evenkia.csv)
- Детальный регламент интеграции, ИБ (152-ФЗ, 187-ФЗ, ФСТЭК) и пилота 2027: [`docs/integration-contract.md`](docs/integration-contract.md)
- Интерактивная схема потоков данных: [`docs/data-flow.html`](docs/data-flow.html)
- Handoff Оперативного штаба (Sprint 4B): [`docs/api/OPS_HQ_V8_HANDOFF.md`](docs/api/OPS_HQ_V8_HANDOFF.md), TS-типы [`docs/api/ops_hq_v8.types.ts`](docs/api/ops_hq_v8.types.ts)

---

## 6. Оперативный штаб и Геоинформационный центр (Sprint 4B)

Полное описание DTO, ошибок, UI→API и curl-примеров — [`docs/api/OPS_HQ_V8_HANDOFF.md`](docs/api/OPS_HQ_V8_HANDOFF.md).

**Хранилище.** PostgreSQL (`OPS_DATABASE_URL`, psycopg 3 + пул). Миграции идемпотентны, применяются при старте.
Без БД legacy-эндпоинты работают как прежде, а доменные (`/api/ops/*`, `/api/alerts`, `/api/jobs`,
`/api/recommendations`, `/hitl/*`) отвечают `503 storage_unavailable`. *Отклонение от исходного ТЗ (SQLite) — по требованию владельца проекта.*

**Принципы.**
- Backend — источник истины для алертов, решений, планов и job; frontend не пересчитывает solver и доменные статусы.
- `null` = «нет данных» (причина в `coverage`/`reason_ru`), не ноль; даты симуляции `YYYY-MM-DD`, `*_at` — UTC ISO.
- Нет утечки будущего: всё на `as_of_date` строится только из данных с датой ≤ `as_of_date`.
- Планы immutable (`plan_id`, `plan_sha256`); принятие — только через LATCH (`/hitl/quote` → `/hitl/commit`), red gate и идемпотентность сохранены; `fgis_write_back = false`.
- Ошибки: `{"detail", "error_code"}`; пагинация `{items, next_cursor, limit}` (`limit` ≤ 200).

| Метод и путь | Назначение |
| :--- | :--- |
| `GET /api/ops/snapshot` | KPI с `metric_metadata`, серия `plan_fact_forecast`, разрезы, состояния сегментов, алерты, рекомендации на дату |
| `GET /api/ops/timeline` | Дневная лента 2026 (`from`/`to`) |
| `GET /api/ops/plans/{plan_id}` · `/comparison` | Сохранённый план · «До / После» по узлу × категории (`TransportLoadItem`) |
| `GET /api/ops/forecasts/{forecast_id}` | Сохранённый прогноз |
| `GET /api/ops/audit` | Единый журнал событий |
| `GET/PATCH /api/alerts…` | Реестр и lifecycle `detected → reviewed → decision_made → resolved` (оптимистичная блокировка `expected_version`) |
| `POST/GET /api/jobs…` | `forecast_inference`, `optimization`, `model_training` (202 + polling `poll_after_ms`, идемпотентность) |
| `GET /api/ml/models…` | Реестр версий модели, capabilities инференса/обучения |
| `GET /api/recommendations…`, `POST …/{id}/decision` | Рекомендации плана; принять (через LATCH) / отклонить с причиной |
| `GET /api/regions/{id}/reference`, `/observations`, `/logistics`, `/compare-2026/timeline` | Справочник, наблюдения, расчётная логистика, дневная ретроспектива |

**Расширения legacy (обратно совместимы).** `POST /reroute` и `/hitl/quote`: необязательные `objective`
(`max_delivery | min_cost | min_risk | balanced`), `max_budget_increase_pct`, `baseline_plan_id`, `allow_aviation`,
`allow_partial_load`, `allow_reallocation` (capability = false). Без них ответ бит-в-бит прежний.
`/hitl/commit` и `/hitl/journal` хранятся в PostgreSQL. `/pareto`: `portfolio_mode = legacy_scenarios` (по умолчанию) | `objectives`.

**Цели.** Лексикографически поверх того же HiGHS LP. Первый уровень — минимум недовоза категории 1, последний — прежняя обобщённая стоимость. `balanced` — нормированная (utopia/nadir) сумма трёх метрик. Бюджет: лимит транспортных затрат = база × (1 + pct/100). База — `saved_plan` (`baseline_plan_id`) или `computed_legacy_baseline`.

