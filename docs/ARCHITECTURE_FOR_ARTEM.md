# Архитектура «Северный завоз AI» — Гайд для Артёма (`solver/` & `tests/`)

> **Команда #3 «АйТам»** · Авиахакатон 2026 («ИИ-Вызов») · Кейс «Северный завоз» (ГК Т1 / «Иннотех»)  
> **Твоя зона владения:** `solver/` + `tests/` (**20 из 100 баллов** жюри + защита блока «Алгоритмы, графы и ограничения» на Q&A)

---

## 1. Вся система за 60 секунд

Мы строим **standalone-модуль поддержки принятия решений (Shadow Mode Sidecar)** — он работает рядом с контуром планирования **без модификации ФГИС «Северный завоз» / «Гостех»**, обмениваясь открытыми JSON/CSV-контрактами.

- **Корпоративные заказчики:** **ПАО «ЛОРП»** (Якутия: р. Яна и р. Индигирка) и **АО «ЕРП»** (Красноярский край, Эвенкия: р. Нижняя Тунгуска).
- **Конечный пользователь:** **главный диспетчер флота**.
- **Главные бизнес-метрики (KPI):**
  1. **Судо-сутки простоя на перекатах** (ЛОРП: `350 000 ₽/судо-сутки`, 88 судов арктической группы; ЕРП: `250 000 ₽/судо-сутки`).
  2. **Коэффициент полезной загрузки флота** (`fleet_load_factor_pct`).
  3. **Предотвращённые затраты на аварийный авиамост и зимник** (авиа в **19×–29× дороже** речного фрахта).
  4. **Выполнение 411-ФЗ:** грузы **1-й категории** (топливо/ТЭР, жизнеобеспечение, медикаменты) имеют жёсткий приоритет над **2-й категорией** (стройматериалы, коммерция).
- **Универсальность:** один и тот же код (`ml/` → `solver/` → `backend/` → `frontend/`) обслуживает **оба региона** из единого конфига `data/regions_2026.json`.

### Общая архитектура (End-to-End Pipeline)

![End-to-End Архитектура Северный завоз AI](assets/artem_architecture_pipeline.svg)

```mermaid
flowchart LR
    subgraph EXT["1. Открытые источники данных (без закрытых госданных)"]
        OM["Open-Meteo Archive & Flood API (GloFAS)"]
        S2["Sentinel-2 NDWI / Sentinel-1 SAR (ДЗЗ для Эвенкии)"]
        AR["Гидропосты AllRivers (Яна / Индигирка)"]
        CFG["data/regions_2026.json (2 региона, флот, тарифы)"]
    end

    subgraph ML["2. Прогнозный слой — Ярослав (ml/)"]
        FMOD["ml/forecast_model.py\nbuild_region_forecast()"]
        FJSON["data/ml_forecast_2026.json\n(p10 / p50 / p90 глубина, риск, окна)"]
    end

    subgraph SOLVER["3. Оптимизационный слой — ТВОЯ ЗОНА (solver/)"]
        MOD["solver/models.py\n(Pydantic-контракты)"]
        OPT["solver/optimizer.py\nsolve_reroute() + compare_2026_retrospective()"]
        CF["Counterfactual Ablations\n(3 стресс-сценария) + ЛОРП/ЕРП KPI"]
    end

    subgraph API["4. Сервис и интерфейс — Семён (backend/, frontend/)"]
        BE["backend/main.py\nFastAPI (8 эндпоинтов)"]
        FE["frontend/\n4 экрана: Карта MapLibre, Прогноз, План, Ретроспектива"]
        EXP["Shadow Mode Export\nJSON Contract + CSV (UTF-8 BOM)"]
    end

    OM & S2 & AR --> FMOD
    CFG --> FMOD
    FMOD --> FJSON
    FMOD -->|"forecast (eff_depth, risk, window)"| OPT
    CFG --> OPT
    MOD -.->|"строгие схемы I/O"| OPT
    OPT --> CF --> BE
    BE --> FE
    BE --> EXP

    style SOLVER fill:#e8f4fd,stroke:#1565c0,stroke-width:2px
```

---

## 2. Карта репозитория и матрица владения

| Участник | Папки владения | Что делает | Вес в рубрике |
| :--- | :--- | :--- | :--- |
| **Артём (`@spTrent`)** | **`solver/`, `tests/`** | **Физика осадки, оптимизатор перераспределения (411-ФЗ), counterfactuals, инвариантные тесты** | **20 б.** |
| **Ярослав (`@Yaroslavfrom50`)** | `ml/`, `data/` | Исторические ряды Open-Meteo (2015–2026 уже в ветке), LightGBM/HGB, ДЗЗ Sentinel, `p10/p50/p90` | 15 б. (+ ДЗЗ) |
| **Семён (`@semayagi`)** | `backend/`, `frontend/`, `scripts/` | FastAPI, офлайн-карта MapLibre GL JS + ECharts, 4 экрана, ретроспектива | 15 б. |
| **Игорь (`@Ai-b0ss`)** | `CONTRACT.md`, `docs/`, `pitch/` | Архитектура, экономика ЛОРП/ЕРП, контракты, питч-дек, интеграция и ревью | 45 б. |

> **Правило границ:** ты свободно развиваешь всё внутри `solver/` и `tests/`. Если захочешь добавить новое поле в `solver/models.py`, сохраняй **обратную совместимость** (новые поля только с default-значениями), чтобы не сломать `backend/main.py` и `frontend/`.

---

## 3. Предметная область и физика (2 региона в `data/regions_2026.json`)

### Сравнение двух пилотных регионов

| Параметр | Якутия 2026 (`yakutia_2026`) | Эвенкия 2026 (`evenkia_2026`) |
| :--- | :--- | :--- |
| **Реки** | Яна, Индигирка | Нижняя Тунгуска |
| **Заказчик / перевозчик** | **ПАО «ЛОРП»** (88 судов аркт. группы) | **АО «ЕРП»** (18 судов на Тунгуске) |
| **План / факт реки (2026)** | `199 000 т` / `143 000 т` (**71.9%**) | `14 500 т` / `11 200 т` (**77.2%**) |
| **Ключевой срыв 2026** | Шторм 28–29.08 (42 м/с) замыл бар Яны; перекаты Диринг-Аян и Сыпной Яр | Мелководье с конца июля; **57 авиарейсов / 225 т** (`~142.5 млн ₽`), рост цен +343% |
| **Узлы в модели (`nodes`)** | `yana_bar`, `yana_ust_kuyga`, `indigirka_sypnoy` | `evenkia_tura`, `evenkia_ilimpiya_north` (8 посёлков) |
| **Статус гидропостов** | `LIVE_ALLRIVERS` | `ARCHIVED_USE_SENTINEL_AND_OPENMETEO` (все 9 постов в архиве с мая 2024) |
| **«Мёртвый зазор»** *(ледостав → зимник)* | **110–125 сут** (`03.10 → 20.01`) | **145–150 сут** (обмеление конца июля → зимник `25.12`) |
| **Ставка простоя судна** | `350 000 ₽ / судо-сутки` | `250 000 ₽ / судо-сутки` |

### Флот, физика осадки и тарифная лестница (`fleet[]`)

![Физика осадки 2026 и тарифная лестница](assets/artem_physics_draft_tariffs.svg)

| Тип транспорта (`type`) | Якутия: грузоп. / осадка / тариф | Эвенкия: грузоп. / осадка / тариф | Мультипликатор vs Река |
| :--- | :--- | :--- | :--- |
| **`RIVER_STANDARD`** *(сухогруз / толкач)* | `2 100 т` · осадка **`290 см`** (пор. `220`) · **`18 000 ₽/т`** | `800 т` · осадка **`210 см`** (пор. `130`) · **`22 000 ₽/т`** | **1.0×** (база) |
| **`LIGHTERAGE_BARGE`** *(лихтеровка / паузка)* | `1 150 т` · осадка **`215 см`** (пор. `140`) · **`27 500 ₽/т`** | `350 т` · осадка **`130 см`** (пор. `85`) · **`34 000 ₽/т`** | **1.5×** |
| **`WINTER_ROAD`** *(автозимник)* | `25 т` · осадка `0 см` · **`45 000 ₽/т`** | `20 т` · осадка `0 см` · **`52 000 ₽/т`** | **2.4×–2.5×** |
| **`AVIATION_AN26`** *(Ан-26 / Ми-8, крайняя мера)* | `4 т` · осадка `0 см` · **`340 000 ₽/т`** | `3.5 т` · осадка `0 см` · **`633 000 ₽/т`** (`2.5 млн ₽/рейс`) | **18.9×–28.8×** |

### Правило честности данных (Slide 10 / Provenance)

Каждое число и действие в системе несёт тег `provenance`:
- `FACT_2026` — подтверждённые факты и тарифы 2026 года (источники в `docs/evidence.md`).
- `MODEL` — результат расчёта ML-модели или твоего солвера.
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
    SLV->>SLV: 3× _compute_plan_core() — counterfactual ablations
    SLV-->>API: ReroutePlan (summary, fleet_metrics, counterfactuals, actions)
    API-->>Disp: JSON (200 OK)
```

### Все 8 REST-эндпоинтов `backend/main.py`

| Метод и путь | Что вызывает в коде | Зачем нужен |
| :--- | :--- | :--- |
| `GET /api/health` | `_load_regions()` | Проверка старта и числа загруженных регионов |
| `GET /api/regions?season=all` | `_load_regions()` | Список регионов (`yakutia_2026`, `evenkia_2026`) |
| `GET /api/regions/{id}/geo` | `data/geo/*.geojson` | GeoJSON для офлайн-карты MapLibre |
| `GET /api/regions/{id}/forecast?water_drop_cm=0` | `build_region_forecast()` | Прогноз глубин, окон прохода и риска (15 б.) |
| **`POST /api/regions/{id}/reroute`** | **`build_region_forecast()` → `solve_reroute()`** | **Главная точка входа твоего солвера (20 б.)** |
| **`GET /api/regions/{id}/compare-2026`** | **`compare_2026_retrospective()`** | **Ретроспектива «факт 2026» vs `baseline` (14 сут) vs `optimistic` (21 сут)** |
| **`GET /api/regions/{id}/export-contract`** | **`build_region_forecast()` → `solve_reroute()`** | **Внешний JSON-контракт для Shadow Mode** |
| **`GET /api/regions/{id}/export-csv`** | **`build_region_forecast()` → `solve_reroute()`** | **Выгрузка плана в Excel (`;` + UTF-8 BOM `\ufeff`)** |

### Схемы данных в `solver/models.py` (замороженный контракт)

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
1. `ACCELERATE_RIVER` — ускоренный приоритетный рейс по высокой воде (до спада).
2. `LIGHTERAGE` — лихтеровка / паузка на перекате (**строго при `eff_depth >= draft_loaded_cm`**).
3. `REALLOCATE_VESSEL` — переброска судна с другого плеча/переката *(сейчас зарезервировано в схеме — отличный кандидат для твоего графового апгрейда!)*.
4. `WINTER_ROAD` — плановый перенос резерва Cat 1 или грузов Cat 2 на автозимник.
5. `AVIATION_LAST_RESORT` — точечный авиамост Ан-26/Ми-8 только для критичного минимума на «мёртвый зазор».

---

## 5. Как сейчас работает `solver/optimizer.py` (Baseline v2.0)

Сейчас в `main` работает детерминированный, физически корректный baseline (`_compute_plan_core`), который уже проходит все тесты и служит **точкой отсчёта (и fallback-ом)** для твоего полноценного алгоритмического/MILP-солвера.

### Логика распределения по каждому узлу (`node`)

![Каскад принятия решений solver/optimizer.py и план апгрейда](assets/artem_solver_cascade.svg)

```mermaid
flowchart TD
    START(["Узел node: c1 = Cat1, c2 = Cat2"]) --> FC["Взять eff_depth из ML-прогноза\n(forecast_min_depth_cm)"]
    FC --> STD["Базовый речной поток cap\nСначала закрываем Cat1, остаток — Cat2"]
    STD --> CHK1{"Есть дефицит Cat1?\n(c1_sf > 0)"}

    CHK1 -- "Нет" --> CAT2
    CHK1 -- "Да" --> ACC{"Шаг 1: Раннее окно?\nnormal_depth >= draft"}
    ACC -- "Да" --> DO_ACC["ACCELERATE_RIVER\nдоля от early_warning_days\nтариф × 1.08 (вовремя до льда)"]
    ACC -- "Нет" --> LGT_CHK
    DO_ACC --> LGT_CHK

    LGT_CHK{"Шаг 2: allow_lighterage\nAND eff_depth >= lighterage.draft?"}
    LGT_CHK -- "Да (физика ОК)" --> DO_LGT["LIGHTERAGE\n62% (baseline) / 78% (optimistic)\n(вовремя до льда)"]
    LGT_CHK -- "Нет (мелко!)" --> REM_CHK
    DO_LGT --> REM_CHK

    REM_CHK{"Шаг 3: Остался дефицит Cat1?"}
    REM_CHK -- "Да, зимник разрешён" --> SPLIT["Разделение остатка:\n4–8% → AVIATION_LAST_RESORT (мёртвый зазор)\n92–96% → WINTER_ROAD (резерв, после ледостава)"]
    REM_CHK -- "Да, зимник запрещён" --> ALL_AV["100% остатка → AVIATION_LAST_RESORT"]
    REM_CHK -- "Нет" --> CAT2

    SPLIT --> CAT2
    ALL_AV --> CAT2

    CAT2{"Есть дефицит Cat2\nAND allow_winter_road?"}
    CAT2 -- "Да" --> DO_CAT2["WINTER_ROAD (Cat2)\nПриоритет Cat1 по 411-ФЗ"]
    CAT2 -- "Нет" --> END(["Итоги: Summary + ЛОРП/ЕРП KPI + 3 Counterfactuals"])
    DO_CAT2 --> END
```

### 3 критически важные вещи в текущем `optimizer.py` (НЕ сломать!)

1. **Жёсткая физика осадки (фикс бага из аудита Codex):**
   - Раньше лихтеровка назначалась даже при падении глубины ниже осадки баржи.
   - Сейчас жёстко проверяется: `lighterage_physically_possible = eff_depth >= lighterage["draft_loaded_cm"]`.
   - Если мелко (`eff_depth < draft_loaded_cm`), лихтеровка **физически блокируется**, и в `explanation_ru` явно пишется причина.
2. **Честное разделение «всего доставлено» vs «вовремя до ледостава»:**
   - `cat1_completion_pct` считает весь доставленный объём Cat 1 (включая плановый зимник).
   - `cat1_timely_pre_freeze_pct` считает **только** то, что успели привезти до ледостава (`RIVER_STANDARD` + `ACCELERATE_RIVER` + `LIGHTERAGE` + `AVIATION_LAST_RESORT`), **исключая** зимник. Жюри за это отдельно хвалит — нет «бумажных 100%».
3. **Counterfactual Ablations (3 встроенных стресс-теста в каждом ответе):**
   - `solve_reroute(..., with_counterfactuals=True)` автоматически пересчитывает 3 контрфактических сценария:
     - `no_lighterage` (отключили лихтеровку),
     - `late_warning_5d` (предупредили за 5 сут вместо 14/21),
     - `no_winter_road` (запретили перенос на зимник),
   - и отдаёт точные дельты `cost_delta_mln_rub` и `aviation_flights_delta` — это сразу доказывает ценность каждого рычага солвера.

---

## 6. Инварианты и проверка (`tests/test_invariants.py`)

CI на GitHub и локальный gate проверяют **6 жёстких инвариантов** (10/10 pytest + 22/22 `acceptance_gate.py`):

| Тест в `tests/test_invariants.py` | Что гарантирует |
| :--- | :--- |
| `test_invariant_determinism` | Два одинаковых вызова `solve_reroute()` дают побитово идентичные `summary` и число `actions`. |
| `test_invariant_mass_conservation_and_411fz_cat1` | `delivered_tons <= total_planned_tons + 0.5` (нет «нарисованных» тонн) и `cat1_completion_pct >= 99.0%` (411-ФЗ). |
| `test_invariant_never_assigns_lighterage_below_draft` | Даже при экстремальном `water_drop_cm=120` ни одно действие `LIGHTERAGE` не имеет `physical_depth_cm < required_draft_cm`. |
| `test_invariant_forecast_to_solver_coupling_and_counterfactuals` | `forecast_coupled == True`, `len(counterfactuals) >= 3`, `fleet_metrics.demurrage_saving_mln_rub > 0`. |
| `test_invariant_optimistic_dominates_baseline` | В ретроспективе `optimistic_cost_saving_mln_rub >= baseline_cost_saving_mln_rub`. |
| `test_invariant_csv_bom_and_geojson_endpoints` | `/export-csv` отдаёт `200` + UTF-8 BOM (`\xef\xbb\xbf`), `/geo` отдаёт валидный `FeatureCollection`. |

### Быстрый запуск у тебя локально

```bash
# 1. Прогнать все юнит- и инвариантные тесты
pytest -q --tb=short

# 2. Прогнать полный приёмочный чеклист (22 проверки)
python scripts/acceptance_gate.py

# 3. Поднять локальный сервер с твоим солвером
uvicorn backend.main:app --reload --port 8000
```

---

## 7. Твой план апгрейда на 20/20 (куда бить алгоритмом)

Текущий `solver/optimizer.py` — это чистый, проверенный baseline. Чтобы жюри на защите и Q&A поставило **максимальные 20/20 за математику**, у тебя есть 4 чётких, независимых шага (делай в отдельной ветке `feat/artem-ten-milp-solver`, пуш каждый час):

### Шаг 1 (Главный рывок): Time-Expanded Network / MILP-оптимизатор
Замени эвристические доли (`0.62`, `0.78`, `0.55`) на **честную задачу линейного / целочисленного программирования** (`scipy.optimize.milp` / HiGHS — ставится без тяжёлых зависимостей, решает за <20 мс) или **Min-Cost Flow** по графу `порт → перекат → узел × временные слоты (декады июня–октября + зимник)`:
- **Переменные:** $x_{i,m,t}$ — тоннаж (или число рейсов) в узел $i$, типом транспорта $m$, в слоте $t$.
- **Целевая функция:** минимизация суммарной стоимости фрахта + штрафов простоя судов (`demurrage_rate`) + жёсткого штрафа за недовоз Cat 1 (`M >> авиа`).
- **Ограничения:**
  1. Баланс спроса по Cat 1 и Cat 2 в каждом узле.
  2. **Физика осадки в слоте $t$:** $x_{i,m,t} = 0$, если $h_{i,t} < d_m$.
  3. **Ограничение флота:** суммарные судо-сутки всех рейсов в слоте $t$ не превышают доступный флот (88 судов ЛОРП / 18 судов ЕРП).
  4. **Фолбэк:** если MILP вдруг infeasible — аккуратный fallback на текущий `_compute_plan_core` (нулевой риск падения на демо).

### Шаг 2 (Issue #12): Подключение реального прогноза Ярослава (`p10 / p50 / p90`)
Ярослав уже скачал реальные ряды Open-Meteo 2015–2026 (`ml/fetch-open-data`) и следующим шагом выгрузит `data/ml_forecast_2026.json` с квантилями глубины `p10`, `p50`, `p90`:
- Забирай в солвере квантили из `forecast["nodes"]` (с безопасным fallback на `forecast_min_depth_cm`, если квантилей ещё нет).
- **Робастный режим:** `baseline` планирует с запасом под `p10/p50`, `optimistic` — под `p50/p90` → получаешь честную математическую интерпретацию разницы сценариев и **Value of Early Warning** (сколько млн ₽ экономит каждый день раннего прогноза).

### Шаг 3: Физика недогруза (TPC) и 5-я мера `REALLOCATE_VESSEL`
- Учти реальный коэффициент **TPC (тонн на 1 см осадки)**: для сухогруза класса «Сибирский» (3 505 т DWT, TPC ≈ 16.5 т/см) снижение глубины с 290 до 220 см срезает грузоподъёмность на ~1 150 т (~33%).
- Включи меру `REALLOCATE_VESSEL` (переброска освободившегося судна с другого плеча на лимитирующий перекат), когда у флота есть резерв.

### Шаг 4: Усиление `tests/test_invariants.py`
Добавь 4 новых теста на свой апгрейд:
- **Монотонность по глубине:** при росте `water_drop_cm` суммарная стоимость плана не должна хаотично падать.
- **Монотонность по горизонту предупреждения:** увеличение `early_warning_days` не ухудшает результат.
- **Граничный тест:** `water_drop_cm=120`, `allow_lighterage=False`, `allow_winter_road=False` → солвер не падает, всё критичное уходит авиацией, инвариант баланса масс держится.
- **Скорость:** `solve_reroute()` + 3 counterfactuals отрабатывает `< 250 мс` на регион (чтобы UI не тормозил).

---

## 8. Чеклист синхронизации с командой

- [ ] Прочитать `solver/models.py`, `solver/optimizer.py`, `tests/test_invariants.py` (10 мин).
- [ ] Создать ветку `feat/artem-ten-milp-solver` от актуального `main`.
- [ ] Прогнать `pytest -q` и `python scripts/acceptance_gate.py` до начала правок (убедиться, что база зелёная).
- [ ] Накидать прототип MILP / Min-Cost Flow и запушить первый коммит в течение часа.
- [ ] Засинхрониться с Ярославом по полям `p10/p50/p90` в `ml/forecast_model.py` (Issue #12).
