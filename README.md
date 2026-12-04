# Северный завоз AI — Команда #3 «АйТам» (Авиахакатон 2026)

Автономная аналитическая система **прогнозирования навигационных срывов и корректировки логистики северного завоза** с открытым контрактом обмена данными (Shadow Mode, без модификации ФГИС «Северный завоз» и без обработки ПДн 152-ФЗ).

Движок спроектирован универсально: региональные параметры, узлы, флот и тарифы вынесены в [`data/regions_2026.json`](data/regions_2026.json). В прототипе загружены два эталонных кейса 2026 года:
- **Якутия 2026** — реки Яна и Индигирка (маловодье на перекатах Диринг-Аян и Сыпной Яр, штормовой фактор 28–29.08.2026).
- **Эвенкия 2026** — Нижняя Тунгуска (срыв летней речной навигации в посёлки Илимпийской группы и экстренный авиамост Ан-26/Ми-8).

## Архитектура и реальный стек

- **Backend / REST API:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2 ([`backend/main.py`](backend/main.py)).
- **Прогнозный модуль (ML):** walk-forward модель гидрометеорологического прогноза на открытых данных Open-Meteo / GloFAS 2015–2026 (`ml/train_forecast.py`, `ml/forecast_model.py`, предрасчитанные офлайн-артефакты в `ml/artifacts/`).
- **Оптимизатор корректировки (Solver):** детерминированный многорежимный каскадный солвер с жёстким инвариантом физической осадки (`physical_depth_cm >= required_draft_cm`), приоритетом 1-й категории по 411-ФЗ, мелкосидящей лихтеровкой, переносом на автозимник и контрфактуальным анализом (`solver/optimizer.py`, `solver/models.py`).
- **Офлайн-интерфейс (4 экрана):** статический HTML/CSS/JS с локальными вендорными сборками MapLibre GL JS и ECharts (`frontend/vendor/`), работает без доступа в интернет и без GPU.
- **Открытые контракты обмена:** OpenAPI 3.1 (`docs/api/openapi.json`), JSON Schema (`docs/contracts/reroute_export.schema.json`), Frictionless Data Package (`docs/contracts/datapackage.json`) и экспорт штабного CSV (UTF-8 BOM).

## Быстрый старт (1 клик)

Скрипты автоматически проверяют или создают `.venv`, выполняют офлайн-предрасчёт `scripts/precompute.py`, запускают FastAPI (`uvicorn`), **дожидаются ответа `HTTP 200` от `/api/health`** и только после этого открывают браузер:

- **Windows:** запустите [`START_DEMO.cmd`](START_DEMO.cmd)
- **Linux / macOS:**
  ```bash
  chmod +x start_demo.sh
  ./start_demo.sh
  ```

## Ручной запуск (Python 3.11+)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt
python scripts/precompute.py
pytest -v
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
- Проверка готовности (Healthcheck): `http://127.0.0.1:8000/api/health`

## Документация проекта

- [docs/README.md](docs/README.md) — полный каталог документации, контрактов и экономических моделей.
- [docs/for-jury.md](docs/for-jury.md) — навигатор соответствия 100-балльной рубрике.
- [CONTRACT.md](CONTRACT.md) — спецификация JSON/REST контракта и режима Shadow Mode.
- [TEAM_WORKFLOW.md](TEAM_WORKFLOW.md) — состав команды, роли и инженерный регламент.
- [docs/ACCEPTANCE_REPORT.md](docs/ACCEPTANCE_REPORT.md) — отчёт автоматической приёмки (`python scripts/acceptance_gate.py`).
