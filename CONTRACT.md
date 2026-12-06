# CONTRACT.md — Открытый контракт данных и REST API (схема `2.0.0`, ядро ML v3 + HiGHS LP)

> **Статус:** синхронизировано с `solver/models.py`, `backend/main.py`, `backend/ops/router.py` и спецификацией [`docs/api/openapi.json`](docs/api/openapi.json) (`OpenAPI 3.1`, `53` пути / `56` операций, `0` пустых схем, `contract_version = 2.0.0`).  
> **Архитектурные границы:** внешний аналитический модуль рядом с ФГИС «Северный завоз» в режиме параллельного расчёта (советчик диспетчера / Shadow Mode), без прямой записи во ФГИС (`fgis_write_back = false`) и без обработки персональных данных (`pdn_152fz_processed = false`, 152-ФЗ).

---

## 1. Маркировка происхождения данных (`provenance`)

Каждый показатель в REST-ответах, CSV-выгрузках, интерфейсе и презентации несёт тег достоверности:

| Тег | Значение | Примеры |
| :--- | :--- | :--- |
| `FACT_2026` | Подтверждённый факт 2026 года с первоисточником ([`docs/evidence.md`](docs/evidence.md)) | Путевые бюллетени РЕЧ-22 «север» АЛБВВП (`data/inputs/lena_bulletins/`); 57 аварийных авиарейсов / 225 т / ~142,5 млн ₽ в Эвенкии; Яна 107/148 тыс. т (72%), Индигирка 36/51 тыс. т (71%, ТЭР 61,3%); шторм 28–29.08.2026 (42 м/с) |
| `FACT_SENTINEL2_STAC` / `FACT_SENTINEL1_SAR` | Спутниковое измерение ДЗЗ (Copernicus / Planetary Computer STAC) | Sentinel-2B L2A (`47WNM`, п. Тура, `11.06` vs `28.07.2026`): площадь воды `−24,78%` (`23,52 → 17,69 км²`, нетто `5,83 км²`), ширина фарватера по `1 444` створам `−25,91%` (`398,4 → 295,2 м`), валовые отмели `6,10 км²`; радар Sentinel-1 SAR RTC сквозь облачность 82–92% |
| `MODEL` | Выход квантильной модели ML v3 (`ml/`), моделей льда/автозимников/штормов или решателя HiGHS LP (`solver/`) | Прогноз глубин `p01/p02/p05/p10/p25/p50` на `1–14` сут, онлайн-калибровка `quantile_calibration`, вероятностный ледостав `ice_closure_curve`, готовность автозимников и штормовой риск, план LP (`PARTIAL_LOAD`, `DEFERRED`), LP-теневые цены, 4 контрфактуала, 2D-чувствительность, ветровой сгон, ретроспектива К1/К2 |
| `ASSUMPTION` | Явное параметрическое допущение ([`docs/limitations.md`](docs/limitations.md)) | Себестоимость простоя судна (ЛОРП `247 тыс. ₽/сут`, ЕРП `210 тыс. ₽/сут`), тарифная сетка модальностей (`18,9–28,8×` авиа/река), смета TCO (`10,0 млн ₽`, стресс `12,0 млн ₽`), синтетическая глубина Эвенкии по GloFAS, сценарная разбивка спроса по узлам |

---

## 2. Потоки данных «Вход / Выход»

| Поток | Состав полей | Формат / стандарт | Периодичность | Источник / Получатель |
| :--- | :--- | :--- | :--- | :--- |
| **Вход 1. Гидрометеорология (28 створов)** | Суточный сток GloFAS v4, температура (FDD/TDD), осадки, снег и ветер за `1996–2026` | `CSV` + `manifest.json` (`data/inputs/points/`, `data/raw_cache/`) | Ежедневно 06:00 UTC | Open-Meteo Flood & Archive API |
| **Вход 2. Путевые бюллетени РЕЧ-22** | Фактические глубины (`exact` и цензурированные `>N см`), уровни, официальные декадные прогнозы и ветер на барах | `CSV` (`data/inputs/lena_bulletins/`) | Ежедневно в навигацию | ФБУ «АЛБВВП» (сводки РЕЧ-22 «север») |
| **Вход 3. Спутниковый ДЗЗ (Sentinel-2 / Sentinel-1 SAR)** | Сцены Sentinel-2B L2A (`47WNM`), маска MNDWI + SCL + `common_valid`, 1 444 створа, отмели `6,10 км²` + радар Sentinel-1 SAR RTC | `STAC JSON` + `GeoJSON` + `PNG` (`data/sentinel_evenkia_2026.json`) | Каждые 5–10 сут (opt-in `apply_dzz_assimilation`) | Copernicus / Microsoft Planetary Computer STAC |
| **Вход 4. Конфиг региона, план 411-ФЗ и флот** | Узлы, сегменты маршрута (`route[]`), спрос по кат. 1–2 (411-ФЗ), флот (осадки, UKC +15 см, TPC, даты готовности), тарифы | `JSON` (`data/regions_2026.json`, 0 ПДн) | При старте сезона + по изменению графика | Диспетчерская ПАО «ЛОРП» / АО «ЕРП», поставщики ТЭР, ЕМО «Росатом Арктика», РЖД |
| **Выход 1. Прогноз глубин, льда и операционных рисков (1–14 сут)** | Ежедневные квантили `p01 ≤ p02 ≤ p05 ≤ p10 ≤ p25 ≤ p50` (`p90 = null`), `quantile_calibration`, якорь `FACT_2026`/`ASSUMPTION`, ледостав `ice_closure_prob/curve`, готовность автозимников `10/20/30 т`, штормовой риск лихтеровки, метрики `metrics_report.json` / `serving_eval_2026.json` | REST `JSON` (`OpenAPI 3.1`), `GeoJSON (RFC 7946)` | Ежедневно + по запросу | Главный диспетчер (Геоинформационный центр / Оперативный штаб → ML-прогнозы) |
| **Выход 2. План HiGHS LP и объяснение решений** | Меры (`ACCELERATE_RIVER`, `PARTIAL_LOAD`, `LIGHTERAGE`, `REALLOCATE_VESSEL`, `WINTER_ROAD`, `AVIATION_LAST_RESORT`, `DEFERRED`, `UNMET_DEMAND`), `passage_checks`, `explain_basis`, LP-теневые цены, `rejected_measures[]`, относительные `±20%` шоки, 4 контрфактуала, ветровой и негидрологический стресс-тест | REST `JSON` (`POST /api/regions/{id}/reroute`, `POST /api/regions/{id}/pareto`, `POST /api/stress-test`, `POST /api/whatif-agent`, `POST /api/regions/{id}/counterfactuals`, `GET /api/regions/{id}/sensitivity`) | По триггеру `P(disruption) >= 0.45` или вручную | Главный диспетчер флота (Оперативный штаб → Оптимизация / Ретроспектива) |
| **Выход 3. Внешний пакет обмена и Паспорт 411-ФЗ** | Валидируемый JSON-пакет с тегами `provenance`, таблица мер для Excel (12 колонок), печатный A4 «Паспорт штабного решения 411-ФЗ» с SHA-256 | `JSON Schema 2020-12`, `CSV UTF-8 BOM` (`datapackage.json`), A4 Print/PDF | По триггеру риска / еженедельная сводка | Региональный координатор 411-ФЗ / внешняя шина без write-back во ФГИС |

---

## 3. Прогноз ML v3, калибровка и правила сценариев

- **Горизонт прогноза:** строго **1–14 суток** (`early_warning_days: 3..14`, `primary_horizon_days = 14`). Декадный (15–60 сут), сезонный и 21-суточный слои удалены из прогноза, решателя, API и интерфейса.
- **Порядок квантилей и калибровка:** `p01 ≤ p02 ≤ p05 ≤ p10 ≤ p25 ≤ p50` (`p90` не прогнозируется и может быть `null`). Нижние квантили `p01–p25` калибруются по каждому участку строго по прошлым данным: взвешенный сдвиг ошибок «факт − квантиль» (полураспад `30` сут) с разбиением по участку, классу стартовой глубины, фазе гидрографа (кроме баров) и горизонту (`1–3`, `4–7`, `8–14` сут). На холодном старте (<15 дней замеров) используется ближайший уровень иерархии (`quantile_calibration`: `segment`, `cold_start_pool`, `none`). На барах добавлен причинный `AR(1)` возврат к равновесной глубине и смешивание с декадным прогнозом РЕЧ-22 (`0,15`).
- **Порог эскалации:** `disruption_probability >= 0.45` (синхронизировано между `ml/`, `backend/main.py`, `docs/integration-contract.md` и UI).
- **Рабочий сценарий и причинный квантиль Ньюсвендора ($\tau^*$):**

| Внутренний ключ (`scenario` / `compare-2026`) | `early_warning_days` | Отображение в UI и экономике (`scenario_label_ru`) | Происхождение (`provenance`) |
| :--- | :---: | :--- | :---: |
| `status_quo_2026` | — | **«Статус-кво 2026»** — ежедневная симуляция симметричного LP без прогноза глубины (инерция «глубина как сегодня») | `MODEL` |
| `baseline` (`baseline_scenario`) | `14` | **«Осторожный (14 сут)»** — ежедневная причинная симуляция ML v3 с симметричным ADP и квантилем Ньюсвендора $\tau^* = \mathrm{clip}(c_u / (2{,}5 c_u + c_{\text{dem}}), 0{,}10, 0{,}45)$ (`0,3835` Якутия, `0,2957` Эвенкия) поверх откалиброванных `p01–p25` и `p50` | `MODEL` |
| Стресс-тест (`−20%` эффекта / `+20%` TCO) | `14` | **«Стресс (−20% эффекта, TCO 12,0 млн ₽)»** — консервативная экономическая проверка в горизонте `≤ 14 суток` | `MODEL / ASSUMPTION` |
| Ветровой и негидрологический стресс (`POST /api/stress-test`) | `14` | Сгонный ветер на барах (Яна/Индигирка до `120 см`, `0 см` для внутренних рек), дефицит топлива (`0–60%`), поломки судов (`0–10`) | `MODEL` |

- **Разовый план vs ежедневная ретроспектива:**
  - В разовом плане (`POST /reroute`, `explain_basis = decision_point_plan`) проход внутри 14 сут проверяется по откалиброванному `p10` (остаточный риск заложен в цену как ожидаемый простой), а перенос партии за горизонт 14 сут помечается мерой **`DEFERRED`** («Отложено»).
  - В ежедневной ретроспективе (`solver/rolling.py`, `compare-2026`) `allow_defer = False`, каждый день решается симметричный LP с ADP и квантилем $\tau^*$, а фактический проход проверяется по реальной глубине на дату (`FACT_2026` РЕЧ-22 в Якутии, синтетика GloFAS в Эвенкии).

---

## 4. Базовые маршруты REST API (`backend/main.py`)

Ниже перечислены базовые и аналитические маршруты (`34` пути; доменные маршруты Оперативного штаба Sprint 4B — ещё `19` путей — описаны в §6; всего в `docs/api/openapi.json` — **`53` пути / `56` HTTP-операций**).

| Метод и путь | Назначение | Ключевые поля / коды |
| :--- | :--- | :--- |
| `GET /api/health` | Статус сервиса, число регионов, готовность Ops БД (`ops_storage_ready`), SHA-256 предрасчёта | `status`, `regions_loaded`, `ops_storage_ready`, `precomputed_sha256` (HTTP `200`/`503`) |
| `GET /api/provenance` | Справочник тегов достоверности (`FACT_2026`, `FACT_SENTINEL2_STAC`, `FACT_SENTINEL1_SAR`, `MODEL`, `ASSUMPTION`) | Словарь описаний и метаданных источников |
| `GET /api/regions` | Реестр подключённых субъектов РФ | `region_id`, `region_name`, `sentinel_available`, `total_arctic_fleet_vessels`, `affected_vessels_count` |
| `GET /api/regions/{region_id}/geo` | Геометрия коридоров, узлов и перекатов | `GeoJSON FeatureCollection (RFC 7946)` (HTTP `404` для неизвестного ID) |
| `GET /api/regions/{region_id}/forecast` | Прогноз ML v3 (`1–14` сут, `p01–p25, p50`, `quantile_calibration`), вероятностный ледостав `ice_model` | Query `water_drop_cm`, `as_of_date`, `season`; `days[]`, `route[]`, `freeze_up_forecast`, `ice_closure_curve`, `metrics` |
| `GET /api/regions/{region_id}/operational-risk` | Операционные риски: готовность автозимников `10/20/30 т` (`ml/ice_road_model.py`, закон Стефана) и 14-суточный штормовой риск лихтеровки (`ml/storm_risk.py`) | Query `as_of_date`; `ice_road_readiness`, `storm_risk`, `provenance` |
| `GET /api/regions/{region_id}/forecast-scrubber` | Предрасчитанная шкала прогнозов на сезон `2026-06-01 .. 2026-10-15` для таймлайна карты | `dates[]`, `as_of_date`, `nodes{}` (`data/forecast_scrubber_2026.json`) |
| `GET /api/plan/{region_id}` | Предрасчитанный базовый план региона на дату решения | `summary`, `actions[]`, `passage_checks` |
| `POST /api/regions/{region_id}/reroute` | Разовый 14-суточный план HiGHS LP с проверкой осадки + UKC `15 см`, `PARTIAL_LOAD`, `DEFERRED`, ветровым сгоном, негидрологическими факторами и целями `objective` | `scenario_label_ru`, `explain_basis`, `summary` (`deferred_tons`, `cat1_timely_pre_freeze_pct`), `passage_checks`, `shadow_prices[]`, `rejected_measures[]`, `robustness` (`±20%`) |
| `POST /api/stress-test` *(+ алиас `POST /api/regions/{region_id}/stress-test`)* | Стресс-тест по `region_id`: сдвиг глубины, ледостава, тарифов, ветровой сгон на барах (`wind_speed_ms`, `wind_direction_deg`), дефицит топлива (`fuel_shortage_pct`), поломки судов (`vessel_breakdown_count`) | `max_wind_setdown_cm`, `water_fleet_capacity_factor`, `motorized_fuel_capacity_factor`, `deferred_tons`, `shoal_profile[]`, `status_badge` |
| `POST /api/whatif-agent` | Нейросимволический What-If советчик (LLM tool calling или офлайн NLU при `OFFLINE_MODE=1` → HiGHS LP, fail-closed отказ на ФГИС write-back) | `status`, `selected_tool`, `parsed_params`, `coe_verified`, `fgis_write_back = false` |
| `GET` / `POST /api/mcp` | Встроенный stateless MCP JSON-RPC 2.0 сервер (5 read-only аналитических инструментов) | `protocol`, `tools_count = 5`, `jsonrpc`, `result` / `error` (`-32602` на `NaN`/`Inf`), `fgis_write_back = false` |
| `POST /api/regions/{region_id}/pareto` | Парето-фронт стратегий (`portfolio_mode = legacy_scenarios \| objectives`) | `strategies[]`, `recommended_strategy_id`, `compute_ms`, `fgis_write_back = false` |
| `POST /api/regions/{region_id}/hitl/quote` · `/commit` · `GET /hitl/journal` | Двухшаговый LATCH-протокол подтверждения решений (`plan_sha256`, `Red-Confirm` гейт, журнал в PostgreSQL) | `quote_id`, `plan_sha256`, `red_gate_required`, `commit_id`, `entries[]` |
| `POST /api/regions/{region_id}/counterfactuals` | Контрфактуальный расчёт вклада 4 рычагов (`no_lighterage`, `no_expedite`, `no_winter_deferral`, `no_storm`) для разового плана | Дельта стоимости, авиарейсов и недовоза при сохранении баланса масс |
| `GET /api/regions/{region_id}/compare-2026` | Причинная 14-суточная ретроспектива 2026: Статус-кво 2026 vs ML v3 + симметричный ADP + Ньюсвендор $\tau^*$ (и справочный `as_was_2026`) | `primary_horizon_days = 14`, `rolling_risk_quantile`, `status_quo_2026`, `baseline_scenario`, `scenario_runs`, `deltas`, `rolling_days`, `failed_trips` |
| `GET /api/regions/{region_id}/sensitivity` | 2D-матрица чувствительности Прогноз → Солвер (`water_drop_cm × early_warning_days`, `p50 = 7,47–11,82 мс`) и асимметрия ошибки прогноза (`−45..+30 см`) | `grid[]`, `forecast_bias_sensitivity[]`, `latency_p50_ms`, `latency_p95_ms` |
| `POST /api/simulate-region` | Сквозной расчёт произвольного третьего региона без правки кода (прогноз + LP + контрфактуалы) | JSON-конфиг региона → `forecast`, `reroute`, `counterfactuals` (HTTP `422` на невалидную схему) |
| `GET /api/regions/template/kolyma_2026` · `POST /api/regions/drop-in` · `DELETE /api/regions/drop-in/{region_id}` | Подключение и удаление нового арктического бассейна (шаблон `kolyma_2026`) в рантайме | JSON-шаблон, валидация `NaN`/`Inf` |
| `GET /api/regions/{region_id}/export-contract` | Внешний JSON-контракт обмена в режиме параллельного расчёта | `fgis_write_back = false`, `pdn_152fz_processed = false`, `shadow_prices`, `rejected_measures`, `robustness`, `SHADOW_MODE_ROADMAP` |
| `GET /api/regions/{region_id}/export-csv` | Таблица мер корректировки для Excel | 12 колонок, `CSV UTF-8 BOM`, схема [`docs/contracts/datapackage.json`](docs/contracts/datapackage.json) |
| `POST /api/validate-contract` | Fail-closed валидатор контракта (типы, границы, ИБ-флаги, `groundings_count == 0`, `mandate_guard_passed`, `provenance`) | `valid`, `errors[]` (блокирует `fgis_write_back=true`, `pdn_152fz_processed=true`, провал `MandateGuard`) |
| `GET /api/sentinel/{region_id}` · `/image` · `/shoals` *(+ legacy `/api/sentinel/evenkia_2026{,/image}`)* | Артефакты ДЗЗ: HTTP `200` для Эвенкии (Sentinel-2B L2A `47WNM` + Sentinel-1 SAR) и Якутии (Sentinel-1 SAR RTC, 25 отмелей `6,64 км²`), HTTP `404` для неподключённых регионов; PNG-снимки и полигоны отмелей | `high_water`, `low_water`, `delta` (`−24,78%` / `−25,91%` / `6,10 км²` валовых при `5,83 км²` нетто), `sar_radar`, `FACT_SENTINEL2_STAC` / `FACT_SENTINEL1_SAR` |
| `GET /api/regions/{region_id}/shoals-sar` | Полигоны отмелей радара Sentinel-1 SAR RTC (`RFC 7946 GeoJSON`, фолбэк `available=false` для новых регионов) | `FeatureCollection`, `FACT_SENTINEL1_SAR` (`13` полигонов Эвенкия / `25` полигонов Якутия) |
| `GET /` | Офлайн React 19 SPA (`frontend/static_app/`) — Геоинформационный центр + Оперативный штаб | `0` внешних CDN URL |

---

## 5. Связанные артефакты контракта

- Машиночитаемая спецификация: [`docs/api/openapi.json`](docs/api/openapi.json)
- JSON Schema экспорта: [`docs/contracts/reroute_export.schema.json`](docs/contracts/reroute_export.schema.json)
- Frictionless Data Package для CSV: [`docs/contracts/datapackage.json`](docs/contracts/datapackage.json)
- Эталонные CSV-выгрузки (живой HiGHS LP): [`docs/contracts/sample_export_yakutia.csv`](docs/contracts/sample_export_yakutia.csv), [`docs/contracts/sample_export_evenkia.csv`](docs/contracts/sample_export_evenkia.csv)
- Регламент интеграции, ИБ (152-ФЗ, 187-ФЗ, ФСТЭК) и пилота 2027: [`docs/integration-contract.md`](docs/integration-contract.md)
- Схема потоков данных: [`docs/data-flow.html`](docs/data-flow.html)
- Спецификация Оперативного штаба (Sprint 4B): [`docs/api/OPS_HQ_V8_HANDOFF.md`](docs/api/OPS_HQ_V8_HANDOFF.md), TS-типы [`docs/api/ops_hq_v8.types.ts`](docs/api/ops_hq_v8.types.ts)

---

## 6. Оперативный штаб и Геоинформационный центр (Sprint 4B)

Подробные DTO, коды ошибок, маппинг UI→API и curl-примеры собраны в [`docs/api/OPS_HQ_V8_HANDOFF.md`](docs/api/OPS_HQ_V8_HANDOFF.md).

**Хранилище.** PostgreSQL (`OPS_DATABASE_URL`, psycopg 3 + пул соединений). Миграции идемпотентны и применяются при старте. Без БД базовые эндпоинты работают из офлайн-артефактов, а доменные (`/api/ops/*`, `/api/alerts`, `/api/jobs`, `/api/recommendations`, `/hitl/*`) отвечают `503 storage_unavailable`. *Переход со SQLite на PostgreSQL выполнен по требованию владельца проекта.*

**Принципы:**
- Backend — единственный источник истины для алертов, решений, планов и job; frontend не пересчитывает solver и статусы.
- `null` означает «нет данных» (причина указана в `coverage`/`reason_ru`), а не ноль; даты симуляции в формате `YYYY-MM-DD`, отметки `*_at` — UTC ISO.
- Утечки будущего нет: срез на `as_of_date` строится только по данным с датой ≤ `as_of_date`.
- Планы неизменяемы (`plan_id`, `plan_sha256`); принятие идёт через LATCH (`/hitl/quote` → `/hitl/commit`), сохранены `Red-Confirm` и идемпотентность; `fgis_write_back = false`.
- Ошибки возвращаются в формате `{"detail", "error_code"}`; пагинация — `{items, next_cursor, limit}` (`limit` ≤ 200).

| Метод и путь | Назначение |
| :--- | :--- |
| `GET /api/ops/snapshot` | KPI с `metric_metadata`, серия `plan_fact_forecast`, разрезы, состояния сегментов, алерты, рекомендации на дату |
| `GET /api/ops/timeline` | Дневная лента 2026 (`from`/`to`) |
| `GET /api/ops/plans/{plan_id}` · `/comparison` | Сохранённый план и сравнение «До / После» по узлу × категории (`TransportLoadItem`) |
| `GET /api/ops/forecasts/{forecast_id}` | Сохранённый прогноз |
| `GET /api/ops/audit` | Единый журнал событий |
| `GET/PATCH /api/alerts…` | Реестр алертов и переходы `detected → reviewed → decision_made → resolved` (оптимистичная блокировка `expected_version`) |
| `POST/GET /api/jobs…` | Фоновые задачи `forecast_inference`, `optimization`, `model_training` (202 + polling `poll_after_ms`, идемпотентность) |
| `GET /api/ml/models…` | Реестр версий модели и capabilities инференса/обучения |
| `GET /api/recommendations…`, `POST …/{id}/decision` | Рекомендации плана: принять (через LATCH) или отклонить с указанием причины |
| `GET /api/regions/{id}/reference`, `/observations`, `/logistics`, `/compare-2026/timeline` | Справочник, наблюдения, расчётная логистика, дневная ретроспектива |

**Обратно совместимые расширения legacy.** В `POST /reroute` и `/hitl/quote` добавлены необязательные поля `objective` (`max_delivery | min_cost | min_risk | balanced`), `max_budget_increase_pct`, `baseline_plan_id`, `allow_aviation`, `allow_partial_load`, `allow_reallocation` (capability = false). Без них ответ остаётся прежним. `/hitl/commit` и `/hitl/journal` пишутся в PostgreSQL. В `/pareto` появился параметр `portfolio_mode = legacy_scenarios` (по умолчанию) | `objectives`.

**Цели оптимизации.** Решаются лексикографически поверх того же HiGHS LP: первый уровень минимизирует недовоз категории 1, последний — обобщённую стоимость. `balanced` — нормированная (utopia/nadir) сумма трёх метрик. Бюджетный лимит = база × (1 + pct/100), где база — `saved_plan` (`baseline_plan_id`) или `computed_legacy_baseline`.
