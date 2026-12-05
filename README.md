# Северный завоз AI — Команда #3 «АйТам» (Авиахакатон 2026)

Автономная аналитическая система **прогнозирования навигационных срывов и корректировки логистики северного завоза (411-ФЗ)** — **внешняя оболочка, органично дополняющая существующую ФГИС «Северный завоз»** в **режиме параллельного расчёта (советчик диспетчера / Shadow Mode)** без прямой записи во ФГИС (`fgis_write_back = false`) и без обработки ПДн (`pdn_152fz_processed = false`, 152-ФЗ).

Движок спроектирован универсально без регионального хардкода (подтверждено AST-тестом и E2E-тестом 3-го синтетического арктического региона): параметры узлов, рек, флота и тарифов вынесены в [`data/regions_2026.json`](data/regions_2026.json). В прототипе загружены два эталонных кейса 2026 года:
- **Якутия 2026** — реки Яна и Индигирка (ПАО «ЛОРП»; маловодье на перекатах Диринг-Аян и Сыпной Яр, штормовой фактор 28–29.08.2026; горизонт ≤14 сут: экономия логистики К2 **`+333,3 млн ₽`** [стресс −20%: **`+266,6 млн ₽`**], К1 ЛОРП **`+13,2 млн ₽`** [стресс −20%: **`+10,56 млн ₽`**], окупаемость `< 1 сезона` в стресс-год / `2,3 года` по EV, теневая цена переката **`16,48 млн ₽/см`**).
- **Эвенкия 2026** — Нижняя Тунгуска (АО «ЕРП»; июльское обмеление при 9 архивных гидропостах и 57 аварийных авиарейсах; горизонт ≤14 сут: экономия К2 **`+93,1 млн ₽`** [стресс −20%: **`+74,5 млн ₽`**], предотвращено **`28` из `57`** авиарейсов, К1 ЕРП **`+1,4 млн ₽`** [стресс −20%: **`+1,12 млн ₽`**], теневая цена переката **`6,24 млн ₽/см`**).

## Архитектура и реальный стек

- **Backend / REST API:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2 (`15+` маршрутов в [`backend/main.py`](backend/main.py), включая параметризованный `/api/sentinel/{region_id}`, `/api/regions/{id}/sensitivity` и `/api/simulate-region`, единый порог эскалации `P(disruption) >= 0.45`).
- **Прогнозный модуль (ML + ДЗЗ):**
  - Строгий walk-forward ансамбль (`Ridge + HistGBR` и `LogReg + HistGBC`, `Train 2015–2024 / Val 2025 / Test 2026` + 5-fold CV) на открытых рядах **Open-Meteo GloFAS v4 + ERA5** (`ml/train_forecast.py`, `ml/forecast_model.py`, Test 2026: `MAE_H = 28,68 см` vs `54,24 см`, `NSE = 0,8186` [Якутия `0,7591` / Эвенкия `0,4439`], `ROC-AUC = 0,9439`, `ECE = 0,0306`, split-conformal `p05 = 97,54%` [Якутия `100%` / Эвенкия `92,62%`] и `p02 = 99,73%`, климатология льда ERA5/Стефан, `SensorHealth / Page CUSUM`).
  - **Реальный ДЗЗ Sentinel-2B L2A STAC по Эвенкии** (`ml/fetch_sentinel_evenkia.py`, `data/sentinel_evenkia_2026.json`, тайл `47WNM`, п. Тура, `11.06` vs `28.07.2026`): площадь воды **−24,78%** (`23,52 → 17,69 км²`, нетто `5,83 км²`), ширина фарватера по `1 444` створам **−25,91%** (`398,4 → 295,2 м`), **`6,10 км²`** валовых обнажённых отмелей (`FACT_SENTINEL2_STAC`). В Якутии спутниковая ДЗЗ-надбавка не применяется (`sentinel_available = false`). В пилоте 2027 дополняется всепогодным радаром Sentinel-1 SAR RTC.
- **Оптимизатор корректировки (Solver):** агрегированный многомодальный **HiGHS MILP (`scipy.optimize.milp`, `p50 = 3,7–4,6 мс`)** с детерминированным фолбэком (`solver/optimizer.py`, `solver/explain.py`, `solver/models.py`): **гружёный ход — полная осадка (+УКЦ `15 см`) `≤ p50`; ТПС снижает полезную загрузку баржи (увеличивая число рейсов); порожний возврат гарантирован по `p05` (`conformal`)** + баровый сгон, защита 1-й кат. 411-ФЗ (`cat1_timely_pre_freeze_pct`: `88,9–91,3%` при горизонте ≤14 сут, всего с зимником `100%`), LP-двойственные теневые цены, журнал отклонённых мер `rejected_measures[]`, fail-closed `MandateGuard (Decimal)`, относительный `±20%` стресс модальных тарифов (`ROBUST` Эвенкия / `SENSITIVE` Якутия), 4 контрфактуала и 2D-анализ чувствительности Прогноз → Солвер.
- **Офлайн-интерфейс (4 экрана):** **React 19 + TypeScript + Vite + нативные SVG + офлайн MapLibre GL JS** (с SVG Mercator WebGL-фолбэком), собран в [`frontend/static_app/`](frontend/static_app/) — `0` внешних CDN URL, интерактивная шторка Sentinel-2B, `DecisionProofPanel`, журнал диспетчера (HITL: Принято / Изменено / Отклонено), 4×5 матрица чувствительности и печатный A4 «Паспорт штабного решения 411-ФЗ».
- **Открытые контракты обмена:** OpenAPI 3.1 (`docs/api/openapi.json`, `0` пустых схем), JSON Schema (`docs/contracts/reroute_export.schema.json`), Frictionless Data Package (`docs/contracts/datapackage.json`), GeoJSON (`RFC 7946`) и штабной 12-колоночный CSV (`UTF-8 BOM`).

## Быстрый старт (1 клик)

Скрипты автоматически проверяют или создают `.venv`, выполняют офлайн-предрасчёт `scripts/precompute.py`, запускают FastAPI (`uvicorn`), **дожидаются ответа `HTTP 200` от `/api/health`** и только после этого открывают браузер:

- **Windows:** запустите [`START_DEMO.cmd`](START_DEMO.cmd)
- **Linux / macOS:**
  ```bash
  chmod +x start_demo.sh
  ./start_demo.sh
  ```

## Ручной запуск и проверка качества (Python 3.11+)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt
python scripts/precompute.py --check
pytest -v
python scripts/acceptance_gate.py
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

## Запуск в Docker (стандартный и офлайн-режим)

Все зависимости и предрасчёт выполняются на этапе сборки [`Dockerfile`](Dockerfile) (без `pip install` при старте контейнера), встроен `HEALTHCHECK` по `/api/health`.

- **Стандартный запуск:**
  ```bash
  docker compose up --build
  ```
- **Офлайн-стенд (сборка заранее, запуск без интернета):**
  ```bash
  docker compose -f docker-compose.offline.yml build
  docker compose -f docker-compose.offline.yml up --no-build
  ```

## Точки входа после запуска

- Интерфейс (4 экрана для жюри): `http://127.0.0.1:8000/`
- Swagger / OpenAPI: `http://127.0.0.1:8000/docs`
- Проверка готовности (Healthcheck + SHA-256): `http://127.0.0.1:8000/api/health`

## Документация, презентация и верификация

- [docs/for-jury.md](docs/for-jury.md) — навигатор соответствия 100-балльной рубрике.
- [pitch/deck_v2.pdf](pitch/deck_v2.pdf) · [pitch/deck_v2_selfcontained.html](pitch/deck_v2_selfcontained.html) — финальная 12-слайдовая презентация (PDF + автономный HTML).
- [docs/README.md](docs/README.md) — полный каталог документации, контрактов и экономических моделей.
- [CONTRACT.md](CONTRACT.md) — спецификация JSON/REST контракта, таблицы Вход/Выход и режима параллельного расчёта.
- [TEAM_WORKFLOW.md](TEAM_WORKFLOW.md) — состав команды, единые роли и инженерный регламент.
- [docs/ACCEPTANCE_REPORT.md](docs/ACCEPTANCE_REPORT.md) — отчёт автоматической приёмки (`python scripts/acceptance_gate.py`) и браузерного E2E (`tests/test_e2e_browser.py`).
