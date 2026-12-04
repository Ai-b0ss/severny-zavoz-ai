# Отчёт автоматической приёмки (`ACCEPTANCE_REPORT.md`)

- **Дата (UTC):** `2026-12-04 22:32:02`
- **Git SHA:** `ea4702f (dirty)`
- **Итог:** **11/11 PASS**

| Проверка | Статус | Детали |
| :--- | :---: | :--- |
| Гигиена репозитория (0 токсичных AI-файлов/токенов) | PASS | 0 toxic AI files, 0 toxic token hits |
| Синтаксис и целостность Python-модулей | PASS | 9 Python modules parsed cleanly |
| Обязательные артефакты проекта (19 шт.) | PASS | All present & non-empty |
| Схема data/regions_2026.json и data/geo/*.geojson | PASS | regions=['evenkia_2026', 'yakutia_2026'], geo features=13/13 |
| Офлайн-чистота frontend/index.html (0 CDN) | PASS | 0 external CDN script/link tags in frontend/index.html |
| Runtime-зависимости (fastapi/pydantic/pytest/httpx) | PASS | All installed |
| ML-артефакты и реальные метрики (ml/artifacts/) | PASS | artifacts=2 (hydro_forecast_bundle.joblib, metrics_walkforward.json) |
| Инварианты солвера (осадка, лихтеровка, 411-ФЗ, контрфакты) | PASS | river_actions=61 draft-OK, lighterage_hits={'yakutia_2026': 5, 'evenkia_2026': 4}, flights-OK |
| API 404/422, OpenAPI, CSV-контракт и /validate-contract | PASS | 404/422, OpenAPI (0 empty), CSV 12-col sync, validator round-trip & bypasses OK |
| Актуальность data/precomputed_2026.json (precompute --check) | PASS | [OK] data/precomputed_2026.json is up to date. |
| Полный прогон pytest (без PydanticDeprecatedSince20) | PASS | 17 passed in 9.38s |
