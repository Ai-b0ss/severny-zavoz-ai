# CONTRACT.md — Замороженный контракт данных и API (v1.0)

Эталонная реализация схем в коде: `solver/models.py` (совместимость Pydantic v1/v2). Автогенерируемая схема: `docs/api/openapi.json`.

## 1. Provenance (происхождение данных)
- `FACT_2026` — подтверждённые данные 2026 года (ссылки в `docs/evidence.md`).
- `MODEL` — результат прогнозной или оптимизационной модели.
- `ASSUMPTION` — явное параметрическое допущение (`docs/limitations.md`).

## 2. REST API эндпоинты (`backend/main.py`)
- `GET /api/health` — статус сервиса и число загруженных регионов.
- `GET /api/regions` — универсальный реестр регионов (`yakutia_2026`, `evenkia_2026`).
- `GET /api/regions/{region_id}/forecast?water_drop_cm=0` — прогноз глубины, окон прохода, риска срыва и метрик (`ml/forecast_model.py`, 15 б.).
- `POST /api/regions/{region_id}/reroute` — детерминированная корректировка логистики (`solver/optimizer.py`, 20 б.) с объяснением каждого решения.
- `GET /api/regions/{region_id}/compare-2026` — ретроспектива «как было в 2026» vs «как было бы» в 2 сценариях (`baseline` и `optimistic`, 15+10 б.).
- `GET /api/regions/{region_id}/export-contract` — внешний JSON-пакет для импорта в систему планирования / Shadow Mode (10 б., без изменения ФГИС).
