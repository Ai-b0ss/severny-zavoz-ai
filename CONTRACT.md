# CONTRACT.md — Открытый контракт данных и REST API (v2.0)

> **Статус:** синхронизировано с `solver/models.py`, `backend/main.py` и автогенерируемой спецификацией [`docs/api/openapi.json`](docs/api/openapi.json) (`OpenAPI 3.1`, `0` пустых схем).  
> **Архитектурное позиционирование:** **внешняя оболочка, органично дополняющая существующую ФГИС «Северный завоз»** в **режиме параллельного расчёта (советчик диспетчера / Shadow Mode)** без прямой записи во ФГИС (`fgis_write_back = false`) и без обработки персональных данных (`pdn_152fz_processed = false`, 152-ФЗ).

---

## 1. Маркировка происхождения данных (`provenance`)

Каждый ключевой показатель в REST-ответах, CSV-выгрузках, UI и презентации несёт явный тег достоверности:

| Тег | Значение | Примеры |
| :--- | :--- | :--- |
| `FACT_2026` | Подтверждённый факт 2026 года с первоисточником ([`docs/evidence.md`](docs/evidence.md)) | 57 аварийных авиарейсов / 225 т / ~142,5 млн ₽ в Эвенкии; Яна 107/148 тыс. т (72%), Индигирка 36/51 тыс. т (71%, ТЭР 61,3%); шторм 28–29.08.2026 (42 м/с); ледостав и открытие зимников |
| `FACT_SENTINEL2_STAC` | Объективное спутниковое измерение ДЗЗ | Sentinel-2B L2A STAC (Microsoft Planetary Computer, тайл `47WNM`, п. Тура): `11.06.2026` vs `28.07.2026` — площадь воды **−24,78%** (`23,52 → 17,69 км²`), ширина фарватера по 1 444 створам **−25,91%** (`398,4 → 295,2 м`), обнажилось **6,10 км²** перекатов |
| `MODEL` | Выход walk-forward ML-модели (`ml/`) или HiGHS MILP-солвера (`solver/`) | Прогноз глубин `p02/p05/p10/p50/p90`, вероятность срыва `P(disruption)`, план HiGHS MILP, LP-теневые цены (`₽/см`, `₽/т`), 4 контрфактуала, 2D-матрица чувствительности, экономия К1/К2 |
| `ASSUMPTION` | Явное параметрическое допущение ([`docs/limitations.md`](docs/limitations.md)) | Себестоимость судо-суток простоя (ЛОРП `247 тыс. ₽/сут`, ЕРП `210 тыс. ₽/сут`), тарифная сетка модальностей, синтетическая разбивка 56 000 т по узлам Якутии |

---

## 2. Таблица потоков «Вход / Выход» (состав, формат, периодичность)

| Поток | Состав полей | Формат / стандарт | Периодичность | Источник / Получатель |
| :--- | :--- | :--- | :--- | :--- |
| **Вход 1. Гидрометеорология** | Суточный сток GloFAS v4, температура (FDD/TDD/Стефан), осадки, ветер (`м/с`), 2015–2026 | `CSV / JSON` (локальный кэш `data/raw_cache/`) | Ежедневно 06:00 UTC | Open-Meteo Flood & Archive API (открытые данные) |
| **Вход 2. Спутниковый ДЗЗ** | Сцены Sentinel-2B L2A (`47WNM`), маска MNDWI, площадь водного зеркала, 1 444 ортогональных створа, обнажённые отмели | `STAC JSON` + `PNG` (`data/sentinel_evenkia_2026.json`) | Каждые 5–10 сут (в пилоте 2027 + всепогодный Sentinel-1 SAR RTC) | Copernicus / Microsoft Planetary Computer STAC |
| **Вход 3. Путевая обстановка (пилот 2027)** | Гарантированные и фактические глубины на лимитирующих перекатах (Диринг-Аян, Сыпной Яр, Верхние перекаты) | `CSV / JSON` | Ежедневно в период навигации | ФБУ «АЛБВВП», ФБУ «Администрация Енисейского бассейна» |
| **Вход 4. Конфиг региона, план 411-ФЗ и флот** | Узлы, спрос по кат. 1–2 (411-ФЗ), флот (осадка в грузу, порожний возврат, UKC +15 см, TPC, лимит паузки), тарифы, стыки ЕМО и ТЭР | `JSON` (`data/regions_2026.json`, 0 ПДн) | При старте сезона + по изменению графика | Диспетчерская ПАО «ЛОРП» / АО «ЕРП», поставщики ТЭР, ЕМО «Росатом Арктика», РЖД |
| **Выход 1. Прогноз глубин и рисков** | Глубины `p02/p05/p10/p50/p90`, окна прохода, даты вскрытия/ледостава/зимника, `disruption_probability`, `sensor_health` / CUSUM, метрики walk-forward ML | REST `JSON` (`OpenAPI 3.1`), `GeoJSON (RFC 7946)` | Ежедневно + по запросу | Главный диспетчер (Экран 1), ГИС-слои |
| **Выход 2. План HiGHS MILP и доказательство решений** | Меры (`ACCELERATE_RIVER`, `REALLOCATE_VESSEL`, `LIGHTERAGE`, `WINTER_ROAD`, `AVIATION_LAST_RESORT`), LP-теневые цены (`₽/см`, `₽/т`), `rejected_measures[]`, `robustness (±20%)`, `solver_diagnostics`, 4 контрфактуала, 2D-чувствительность, журнал диспетчера (HITL) | REST `JSON` (`POST /reroute`, `POST /counterfactuals`, `GET /sensitivity`) | По триггеру **`P(disruption) >= 0.45`** или вручную | Главный диспетчер флота (Экраны 2–3) |
| **Выход 3. Внешний пакет обмена и Паспорт 411-ФЗ** | Валидируемый JSON-пакет с тегами `provenance`, таблица мер для Excel/штаба (12 колонок), печатный A4 «Паспорт штабного решения 411-ФЗ» с SHA-256 | `JSON Schema 2020-12`, `CSV UTF-8 BOM` (Frictionless `datapackage.json`), A4 Print/PDF | По триггеру риска / еженедельная сводка | Региональный координатор 411-ФЗ / внешняя шина без write-back во ФГИС (Экран 4) |

---

## 3. Единые правила сценариев и порогов

- **Порог триггера эскалации (единый во всех модулях):** `disruption_probability >= 0.45` (синхронизировано между `ml/`, `backend/main.py`, `docs/integration-contract.md` и UI).
- **Именование сценариев:**
  - `scenario = "baseline"` (`early_warning_days = 14`) — в UI и экономике отображается как **«Осторожный (14 сут)»** (консервативный порог предупреждения).
  - `scenario = "optimistic"` (`early_warning_days = 21`) — в UI и экономике отображается как **«Базовый (21 сут + ДЗЗ)»** (целевой контур с ДЗЗ и ранней отгрузкой).
- **Два операционных контура:**
  1. *Оперативный контур по ходу рейса/навигации* — пересчёт HiGHS MILP при обновлении 7–21-дневного прогноза перед перекатом (с фиксацией решения диспетчера: «Принято / Изменено / Отклонено»).
  2. *Пост-рейсовый контур план-факт* — обратная связь фактических глубин, простоев и отгрузок для перекалибровки прогнозной модели и тарифных коэффициентов.

---

## 4. Полный каталог REST API (`backend/main.py`)

| Метод и путь | Назначение | Ключевые поля / коды |
| :--- | :--- | :--- |
| `GET /api/health` | Статус сервиса, число регионов, SHA-256 предрасчёта | `status`, `regions_loaded`, `precomputed_sha256` (HTTP `200`/`503`) |
| `GET /api/regions` | Реестр подключённых субъектов РФ без хардкода | `region_id`, `region_name`, `sentinel_available`, флот |
| `GET /api/regions/{region_id}/geo` | Геометрия коридоров, узлов и перекатов | `GeoJSON FeatureCollection (RFC 7946)` (HTTP `404` для неизвестного ID) |
| `GET /api/regions/{region_id}/forecast` | Walk-forward ML-прогноз, окна прохода, ледостав/зимник, `sensor_health`/CUSUM, метрики | Query `water_drop_cm`, `season`; `alert_threshold = 0.45`, `p02/p05/p10/p50/p90` |
| `POST /api/regions/{region_id}/reroute` | Оптимизация HiGHS MILP (`scipy.optimize.milp` + фолбэк) с физикой осадки, UKC +15 см, порожним возвратом, TPC и 411-ФЗ | `summary` (вкл. `cat1_timely_pre_freeze_pct`), `fleet_metrics`, `shadow_prices[]`, `rejected_measures[]`, `robustness`, `solver_diagnostics` |
| `POST /api/regions/{region_id}/counterfactuals` | Единый контрфактуальный расчёт вклада 4 рычагов (`no_lighterage`, `no_expedite`, `no_winter_deferral`, `no_storm`) | Дельта стоимости, авиарейсов и тоннажа при сохранении баланса масс |
| `GET /api/regions/{region_id}/compare-2026` | Ретроспектива «Как было в 2026» vs MILP «Осторожный (14 сут)» и «Базовый (21 сут + ДЗЗ)» | `as_was_2026`, `baseline_scenario`, `optimistic_scenario`, `deltas` |
| `GET /api/regions/{region_id}/sensitivity` | 2D-матрица чувствительности **Прогноз → Солвер** (`water_drop_cm × early_warning_days`, `p50 = 4,9–5,1 мс`) и асимметрия ошибки прогноза (`−45..+30 см`) | `grid[]`, `forecast_bias_sensitivity[]`, `latency_p50_ms`, `latency_p95_ms`, `computed_lead_warning_days` |
| `POST /api/simulate-region` | Сквозной расчёт произвольного 3-го невиданного региона без правки кода (прогноз + HiGHS MILP + контрфактуалы) | Произвольный JSON-конфиг региона → `forecast`, `reroute`, `counterfactuals` |
| `GET /api/regions/{region_id}/export-contract` | Полный внешний JSON-пакет обмена в режиме параллельного расчёта | `fgis_write_back = false`, `pdn_152fz_processed = false`, `solver_backend`, `shadow_prices`, `rejected_measures`, `robustness`, `SHADOW_MODE_ROADMAP` |
| `GET /api/regions/{region_id}/export-csv` | Штабная таблица мер корректировки для Excel | 12 колонок, `CSV UTF-8 BOM`, схема [`docs/contracts/datapackage.json`](docs/contracts/datapackage.json) |
| `POST /api/validate-contract` | Fail-closed валидатор контракта (типы, границы, ИБ-флаги, `provenance`) | `valid`, `violations[]` (блокирует `fgis_write_back=true` и `pdn_152fz_processed=true`) |
| `GET /api/sentinel/evenkia_2026` | Реальный артефакт ДЗЗ Sentinel-2B L2A STAC (`47WNM`, п. Тура) | `high_water`, `low_water`, `delta` (`−24,78%` / `−25,91%` / `6,10 км²`), `FACT_SENTINEL2_STAC` |
| `GET /api/sentinel/evenkia_2026/image` | Композитное 3-панельное изображение Sentinel-2B (`1920×1040` PNG) | Локальный офлайн-файл `docs/assets/sentinel_evenkia_compare.png` |
| `GET /` | Офлайн React 19 SPA (`frontend/static_app/`) | 0 внешних CDN URL |

---

## 5. Связанные артефакты контракта

- Машиночитаемая спецификация: [`docs/api/openapi.json`](docs/api/openapi.json)
- JSON Schema экспорта: [`docs/contracts/reroute_export.schema.json`](docs/contracts/reroute_export.schema.json)
- Frictionless Data Package для CSV: [`docs/contracts/datapackage.json`](docs/contracts/datapackage.json)
- Эталонные CSV-выгрузки (живой HiGHS MILP): [`docs/contracts/sample_export_yakutia.csv`](docs/contracts/sample_export_yakutia.csv), [`docs/contracts/sample_export_evenkia.csv`](docs/contracts/sample_export_evenkia.csv)
- Детальный регламент интеграции, ИБ (152-ФЗ, 187-ФЗ, ФСТЭК) и пилота 2027: [`docs/integration-contract.md`](docs/integration-contract.md)
- Интерактивная схема потоков данных: [`docs/data-flow.html`](docs/data-flow.html)
