# Архитектура «Северный завоз AI» — Техническое описание модуля оптимизации (`solver/` & `tests/`)

> **Команда #3 «АйТам»** · Авиахакатон 2026 («ИИ-Вызов») · Кейс «Северный завоз» (ГК Т1 / «Иннотех»)  
> **Модуль:** `solver/` + `tests/` (**20 из 100 баллов** рубрики — алгоритмы, физические ограничения и инвариантные тесты)

---

## 1. Обзор системы

Система представляет собой **автономный модуль поддержки принятия решений (Shadow Mode)** — он работает рядом с контуром планирования **без модификации ФГИС «Северный завоз» / «Гостех»**, обмениваясь открытыми JSON/CSV-контрактами.

- **Ключевые контуры и стейкхолдеры:** корпоративные речные перевозчики **ПАО «ЛОРП»** (Якутия: р. Яна и р. Индигирка) и **АО «ЕРП»** (Красноярский край, Эвенкия: р. Нижняя Тунгуска), региональный координатор северного завоза, ЕМО по 411-ФЗ (ГК «Росатом»), поставщики ТЭР и АЛБВВП.
- **Конечный пользователь:** **главный диспетчер флота / штаб северного завоза**.
- **Главные бизнес-метрики (KPI):**
  1. **Судо-сутки простоя на перекатах** (корпоративный контур ЛОРП/ЕРП).
  2. **Коэффициент полезной загрузки флота** (`fleet_load_factor_pct`).
  3. **Предотвращённые затраты на аварийный авиамост и экстренный дозавоз** (бюджетный контур субъекта РФ).
  4. **Выполнение 411-ФЗ:** грузы **1-й категории** (топливо/ТЭР, жизнеобеспечение, медикаменты) имеют жёсткий приоритет над **2-й категорией** (стройматериалы, коммерция).
- **Универсальность:** единый код (`ml/` → `solver/` → `backend/` → `frontend/`) обслуживает **любой регион** из единого конфига `data/regions_2026.json`.

### Общая архитектура (End-to-End Pipeline)

![End-to-End Архитектура Северный завоз AI](assets/artem_architecture_pipeline.svg)

```mermaid
flowchart LR
    subgraph EXT["1. Открытые источники данных (без закрытых госданных)"]
        OM["Open-Meteo Archive & Flood API (GloFAS 2015-2026)"]
        AR["Гидрометеоданные створов Яны, Индигирки и Н. Тунгуски"]
        CFG["data/regions_2026.json (регионы, флот, тарифы)"]
    end

    subgraph ML["2. Прогнозный слой (ml/)"]
        FMOD["ml/forecast_model.py\nbuild_region_forecast()"]
        FART["ml/artifacts/\nобученная модель + реальные метрики"]
    end

    subgraph SOLVER["3. Оптимизационный слой (solver/)"]
        MOD["solver/models.py\n(Pydantic-контракты)"]
        OPT["solver/optimizer.py\nsolve_reroute() + compare_2026_retrospective()"]
        CF["Единый Counterfactual Engine\n(4 рычага) + корпоративные KPI"]
    end

    subgraph API["4. Сервис и интерфейс (backend/, frontend/)"]
        BE["backend/main.py\nFastAPI (10 API-эндпоинтов)"]
        FE["frontend/\n4 офлайн-экрана: MapLibre, Прогноз, План, Ретроспектива"]
        EXP["Shadow Mode Export\nJSON Contract + CSV (UTF-8 BOM)"]
    end

    OM & AR --> FMOD
    CFG --> FMOD
    FART --> FMOD
    FMOD -->|"forecast (eff_depth, risk, window)"| OPT
    CFG --> OPT
    MOD -.->|"строгие схемы I/O"| OPT
    OPT --> CF --> BE
    BE --> FE
    BE --> EXP

    style SOLVER fill:#e8f4fd,stroke:#1565c0,stroke-width:2px
```

---

## 2. Карта модулей и границ контрактов

| Модуль | Папки | Назначение | Вес в рубрике |
| :--- | :--- | :--- | :--- |
| **Оптимизация и тесты** | **`solver/`, `tests/`** | **Физика осадки, каскадный оптимизатор (411-ФЗ), counterfactuals, инвариантные тесты** | **20 б.** |
| **Данные и ML** | `ml/`, `data/` | Исторические ряды Open-Meteo/GloFAS (2015–2026), walk-forward обучение (`Ridge` / `GradientBoosting`), артефакты `ml/artifacts/` | 15 б. |
| **API, UI и DevOps** | `backend/`, `frontend/`, `scripts/` | FastAPI, офлайн-карта MapLibre GL JS + ECharts, 4 экрана, ретроспектива, Docker/скрипты запуска | 15 б. |
| **Архитектура и экономика** | `CONTRACT.md`, `docs/`, `pitch/` | Архитектура, экономика ЛОРП/ЕРП и бюджета, открытые контракты, материалы защиты | 45 б. |

> **Правило обратной совместимости:** при добавлении новых полей в `solver/models.py` задаются значения по умолчанию, чтобы сохранять совместимость с `backend/main.py`, `frontend/` и внешними потребителями контракта.

---

## 3. Предметная область и физика (`data/regions_2026.json`)

### Сравнение двух пилотных регионов

| Параметр | Якутия 2026 (`yakutia_2026`) | Эвенкия 2026 (`evenkia_2026`) |
| :--- | :--- | :--- |
| **Реки** | Яна, Индигирка | Нижняя Тунгуска |
| **Речной перевозчик** | **ПАО «ЛОРП»** (88 судов аркт. группы) | **АО «ЕРП»** (18 судов на Тунгуске) |
| **План / факт реки (2026)** | `199 000 т` / `143 000 т` (**71.9%**) | `14 500 т` / `11 200 т` (**77.2%**) |
| **Ключевой срыв 2026** | Шторм 28–29.08 (42 м/с) замыл бар Яны; перекаты Диринг-Аян и Сыпной Яр | Мелководье с конца июля; **57 авиарейсов / 225 т**, рост цен на продовольствие |
| **Узлы в модели (`nodes`)** | `yana_bar`, `yana_ust_kuyga`, `indigirka_sypnoy` | `evenkia_tura`, `evenkia_ilimpiya_north` |
| **«Мёртвый зазор»** *(ледостав → зимник)* | `03.10 → 20.01` | Обмеление конца июля → открытие автозимника **`25.12.2026`** |
| **Ставка простоя судна** | `350 000 ₽ / судо-сутки` | `250 000 ₽ / судо-сутки` |

### Флот, физика осадки и тарифная лестница (`fleet[]`)

![Физика осадки 2026 и тарифная лестница](assets/artem_physics_draft_tariffs.svg)

| Тип транспорта (`type`) | Якутия: грузоп. / осадка / тариф | Эвенкия: грузоп. / осадка / тариф | Мультипликатор vs Река |
| :--- | :--- | :--- | :--- |
| **`RIVER_STANDARD`** *(сухогруз / толкач)* | `2 100 т` · осадка **`290 см`** (пор. `220`) · **`18 000 ₽/т`** | `800 т` · осадка **`210 см`** (пор. `130`) · **`22 000 ₽/т`** | **1.0×** (база) |
| **`LIGHTERAGE_BARGE`** *(лихтеровка / паузка)* | `1 150 т` · осадка **`215 см`** (пор. `140`) · **`27 500 ₽/т`** | `350 т` · осадка **`130 см`** (пор. `85`) · **`34 000 ₽/т`** | **1.5×** |
| **`WINTER_ROAD`** *(автозимник)* | `25 т` · осадка `0 см` · **`45 000 ₽/т`** | `20 т` · осадка `0 см` · **`52 000 ₽/т`** | **2.4×–2.5×** |
| **`AVIATION_AN26`** *(Ан-26 / Ми-8, крайняя мера)* | `4 т` · осадка `0 см` · **`340 000 ₽/т`** | `3.5 т` · осадка `0 см` · **`633 000 ₽/т`** (`2.5 млн ₽/рейс`) | **18.9×–28.8×** |

### Маркировка происхождения данных (`provenance`)

Каждое число и действие в системе несёт тег `provenance`:
- `FACT_2026` — подтверждённые факты и тарифы 2026 года (источники в `docs/evidence.md`).
- `MODEL` — результат расчёта ML-модели или оптимизатора.
- `ASSUMPTION` — явное параметрическое допущение (например, тариф лихтеровки или доля критического минимума).

---

## 4. Контракты и поток вызовов (`ML → Solver → Backend`)

### Жизненный цикл запроса (`Sequence Diagram`)

```mermaid
sequenceDiagram
    actor Disp as Диспетчер / UI
    participant API as backend/main.py (FastAPI)
    participant ML as ml/forecast_model.py
    participant SLV as solver/optimizer.py

    Disp->>API: POST /api/regions/{region_id}/reroute (RerouteRequest)
    API->>ML: build_region_forecast(region, water_drop_cm)
    ML-->>API: forecast {nodes[forecast_min_depth_cm, risk, window], metrics}
    API->>SLV: solve_reroute(region, req, forecast=fc, with_counterfactuals=True)
    SLV->>SLV: _compute_plan_core() — основной расчёт (физика осадки + 411-ФЗ)
    SLV->>SLV: Единый расчёт counterfactuals (рычаги оптимизации)
    SLV-->>API: ReroutePlan (summary, fleet_metrics, counterfactuals, actions)
    API-->>Disp: JSON (200 OK)
```

### Основные REST-эндпоинты `backend/main.py`

| Метод и путь | Что вызывает в коде | Назначение |
| :--- | :--- | :--- |
| `GET /api/health` | `_load_regions()` | Проверка готовности сервиса и числа загруженных регионов |
| `GET /api/regions` | `_load_regions()` | Список регионов (`yakutia_2026`, `evenkia_2026`) |
| `GET /api/regions/{id}/geo` | `data/geo/*.geojson` | GeoJSON для офлайн-карты MapLibre (возвращает `404` для неизвестного `region_id`) |
| `GET /api/regions/{id}/forecast` | `build_region_forecast()` | Прогноз глубин, окон прохода и риска срыва |
| **`POST /api/regions/{id}/reroute`** | **`build_region_forecast()` → `solve_reroute()`** | **Главная точка входа оптимизатора** |
| **`POST /api/regions/{id}/counterfactuals`** | **Единый counterfactual-движок `solver/optimizer.py`** | **Оценка вклада рычагов (лихтеровка, раннее предупреждение, зимник, шторм)** |
| **`GET /api/regions/{id}/compare-2026`** | **`compare_2026_retrospective()`** | **Ретроспектива «факт 2026» vs `baseline` и `optimistic`** |
| **`GET /api/regions/{id}/export-contract`** | **`build_region_forecast()` → `solve_reroute()`** | **Внешний JSON-контракт для Shadow Mode** |
| **`GET /api/regions/{id}/export-csv`** | **`build_region_forecast()` → `solve_reroute()`** | **Выгрузка плана в Excel (`;` + UTF-8 BOM `\ufeff`), согласованная с `datapackage.json`** |
| **`POST /api/validate-contract`** | **Валидатор контракта Shadow Mode** | **Проверка структуры, границ безопасности и инвариантов 411-ФЗ** |

### Схемы данных в `solver/models.py`

```mermaid
classDiagram
    class RerouteRequest {
        +int water_drop_cm = 0 [0..120]
        +int early_warning_days = 14 [3..35]
        +bool storm_disruption = True
        +bool allow_lighterage = True
        +bool allow_winter_road = True
        +Literal scenario = "baseline" | "optimistic"
    }

    class ReroutePlan {
        +str region_id
        +str region_name
        +str scenario
        +bool forecast_coupled = True
        +RerouteRequest request
        +RerouteSummary summary
        +CorporateFleetMetrics fleet_metrics
        +list~CounterfactualImpact~ counterfactuals
        +list~RerouteAction~ actions
    }

    class RerouteSummary {
        +float total_planned_tons
        +float delivered_tons
        +float completion_pct
        +float cat1_planned_tons
        +float cat1_delivered_tons
        +float cat1_completion_pct
        +float cat1_timely_pre_freeze_tons
        +float cat1_timely_pre_freeze_pct
        +float total_cost_mln_rub
        +float lighterage_tons
        +float winter_road_tons
        +float aviation_tons
        +int aviation_flights_count
    }

    class CorporateFleetMetrics {
        +str carrier_name
        +int demurrage_rate_rub_per_day
        +float saved_vessel_days
        +float demurrage_saving_mln_rub
        +float fleet_load_factor_pct
    }

    class RerouteAction {
        +str node_id
        +str node_name
        +str river
        +MeasureType measure_type
        +str measure_label_ru
        +Literal cargo_category [1 | 2]
        +float tons
        +float cost_mln_rub
        +int lead_time_days
        +int physical_depth_cm
        +int required_draft_cm
        +str explanation_ru
        +Provenance provenance
    }

    class CounterfactualImpact {
        +str lever
        +str label_ru
        +float cost_delta_mln_rub
        +int aviation_flights_delta
        +str explanation_ru
    }

    ReroutePlan *-- RerouteRequest
    ReroutePlan *-- RerouteSummary
    ReroutePlan *-- CorporateFleetMetrics
    ReroutePlan *-- CounterfactualImpact
    ReroutePlan *-- RerouteAction
```

Допустимые значения `MeasureType`:
1. `ACCELERATE_RIVER` — ускоренный приоритетный рейс по высокой воде (строго при `physical_depth_cm >= required_draft_cm`).
2. `LIGHTERAGE` — лихтеровка / паузка на перекате (строго при `physical_depth_cm >= lighterage.draft_loaded_cm`).
3. `REALLOCATE_VESSEL` — переброска судна с другого плеча/переката (зарезервировано в схеме для расширения).
4. `WINTER_ROAD` — плановый перенос резерва Cat 1 или грузов Cat 2 на автозимник.
5. `AVIATION_LAST_RESORT` — точечный авиамост Ан-26/Ми-8 только для критичного минимума на «мёртвый зазор».

---

## 5. Логика работы `solver/optimizer.py`

В `solver/optimizer.py` реализован детерминированный многорежимный каскадный оптимизатор с жёсткой валидацией физической осадки и сохранением баланса грузов.

### Логика распределения по каждому узлу (`node`)

![Каскад принятия решений solver/optimizer.py](assets/artem_solver_cascade.svg)

```mermaid
flowchart TD
    START(["Узел node: c1 = Cat1, c2 = Cat2"]) --> FC["Взять eff_depth из ML-прогноза\n(forecast_min_depth_cm)"]
    FC --> STD["Базовый речной поток cap\nСначала закрываем Cat1, остаток — Cat2"]
    STD --> CHK1{"Есть дефицит Cat1?\n(c1_sf > 0)"}

    CHK1 -- "Нет" --> CAT2
    CHK1 -- "Да" --> ACC{"Шаг 1: Раннее окно?\nphysical_depth >= river_std.draft"}
    ACC -- "Да" --> DO_ACC["ACCELERATE_RIVER\nдоля от early_warning_days\n(вовремя до льда)"]
    ACC -- "Нет" --> LGT_CHK
    DO_ACC --> LGT_CHK

    LGT_CHK{"Шаг 2: allow_lighterage\nAND eff_depth >= lighterage.draft?"}
    LGT_CHK -- "Да (физика ОК)" --> DO_LGT["LIGHTERAGE\nмелкосидящая паузка\n(вовремя до льда)"]
    LGT_CHK -- "Нет (мелко!)" --> REM_CHK
    DO_LGT --> REM_CHK

    REM_CHK{"Шаг 3: Остался дефицит Cat1?"}
    REM_CHK -- "Да, зимник разрешён" --> SPLIT["Разделение остатка:\nкритичный минимум → AVIATION_LAST_RESORT\nрезерв → WINTER_ROAD"]
    REM_CHK -- "Да, зимник запрещён" --> ALL_AV["Остаток → AVIATION_LAST_RESORT"]
    REM_CHK -- "Нет" --> CAT2

    SPLIT --> CAT2
    ALL_AV --> CAT2

    CAT2{"Есть дефицит Cat2\nAND allow_winter_road?"}
    CAT2 -- "Да" --> DO_CAT2["WINTER_ROAD (Cat2)\nПриоритет Cat1 по 411-ФЗ"]
    CAT2 -- "Нет" --> END(["Итоги: Summary + Fleet KPI + Counterfactuals"])
    DO_CAT2 --> END
```

### 3 ключевых инварианта `solver/optimizer.py`

1. **Жёсткая физика осадки для каждого водного действия:**
   - Ни `ACCELERATE_RIVER`, ни `LIGHTERAGE` не могут быть назначены при `physical_depth_cm < required_draft_cm`.
   - При падении глубины ниже осадки основного судна (`RIVER_STANDARD`), но выше осадки мелкосидящей баржи (`LIGHTERAGE_BARGE`), активируется лихтеровка; при ещё меньшей глубине водный путь блокируется с явным объяснением в `explanation_ru`.
2. **Честное разделение «всего доставлено» vs «вовремя до ледостава»:**
   - `cat1_completion_pct` считает весь доставленный объём Cat 1 (включая плановый зимник).
   - `cat1_timely_pre_freeze_pct` считает **только** объём, доставленный до ледостава (`RIVER_STANDARD` + `ACCELERATE_RIVER` + `LIGHTERAGE` + `AVIATION_LAST_RESORT`), исключая зимник.
3. **Единый Counterfactual Engine с сохранением баланса грузов:**
   - Контрфактические сценарии (`no_lighterage`, `late_warning_5d`, `no_winter_road`, `no_storm`) рассчитываются единой функцией в `solver/optimizer.py`, переиспользуемой как в `/reroute`, так и в `/counterfactuals`, с корректным учётом замещения объёмов.

---

## 6. Инварианты и локальная проверка (`tests/`)

Автотесты (`tests/test_invariants.py`, `tests/test_solver.py`) и приёмочный гейт (`scripts/acceptance_gate.py`) проверяют:
- детерминированность расчётов `solve_reroute()`;
- закон сохранения массы и приоритет 1-й категории 411-ФЗ (`cat1_completion_pct >= 99.0%`);
- жёсткий инвариант физической осадки (`physical_depth_cm >= required_draft_cm`) на каждом водном действии;
- реальную активацию лихтеровки (`lighterage_tons > 0`) в мелководных сценариях;
- экономическую и физическую корректность контрфактов и ретроспективы (предотвращённые авиарейсы не превышают базовые);
- строгое соответствие OpenAPI, JSON Schema, CSV `datapackage.json` и отрицательные API-тесты (`404` на неизвестный регион, отклонение невалидных контрактов).

### Быстрый локальный запуск

```bash
# 1. Предрасчёт артефактов и OpenAPI
python scripts/precompute.py

# 2. Юнит- и инвариантные тесты
pytest -v

# 3. Полный приёмочный чеклист
python scripts/acceptance_gate.py

# 4. Локальный сервер FastAPI
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

---

## 7. Направления дальнейшего развития оптимизатора (Roadmap после прототипа)

1. **Сетевая MILP / Min-Cost Flow формулировка по декадам навигации** (`scipy.optimize.milp` / HiGHS) с явным ограничением числа судо-суток доступного флота и безопасным фолбэком на детерминированный каскад.
2. **Учёт коэффициента TPC (тонн на 1 см осадки)** для расчёта частичной недогрузки судов при промежуточных глубинах перекатов.
3. **Активация 5-й меры `REALLOCATE_VESSEL`** (переброска свободного судна между плечами при резерве провозной способности).
