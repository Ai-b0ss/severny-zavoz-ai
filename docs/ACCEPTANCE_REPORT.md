# Отчёт автоматической приёмки (`ACCEPTANCE_REPORT.md`)

- **Дата (UTC):** `2026-12-05 21:50:00`
- **Ветка:** `feat/grand-ml-v3-merge`
- **Итог:** **12/12 PASS**

| Проверка | Статус | Детали |
| :--- | :---: | :--- |
| Гигиена репозитория (0 токсичных AI-файлов/токенов) | PASS | 0 toxic AI files, 0 toxic token hits |
| Синтаксис и целостность Python-модулей | PASS | 76 Python modules parsed cleanly |
| Обязательные артефакты проекта (19 шт.) | PASS | All present & non-empty (`docs/BENCHMARKS_2026.md` preserved; `docs/prompt-for-issue12.md` absent) |
| Схема `data/regions_2026.json` и `data/geo/*.geojson` | PASS | `regions=['evenkia_2026', 'yakutia_2026']`, geo features=13/13 |
| Офлайн-чистота React 19 SPA `frontend/static_app` (0 CDN) | PASS | React 19 SPA ready (js=2, css=1, refs=3), 0 external CDN URLs, 3 162 offline map tiles |
| Презентация `deck_v2` (HTML/PDF), скрины 1920x1080, QA и `sensitivity_grid` | PASS | screens=4x(1920x1080), deck_v2 HTML/selfcontained/PDF (12 pp), QA cheatsheet, sensitivity_grid OK |
| Числовая синхронизация LP/MILP (`precomputed ↔ экономика ↔ deck_v2`) | PASS | Synced 14d Newsvendor figures (`+65.64/+41.17/+106.81M`, K1 `+54.09/+11.24`, K2 `+11.55/+29.93`, stress `-20%`); `verify_pitch_numbers.py --strict`: 220/220 (100.00%, 0 drift) |
| Отсутствие устаревших формулировок и CP2-запрещённых фраз | PASS | 0 legacy denials across 28 docs/pitch files; `test_defense_hygiene.py`: 43 passed; `build_clean_defense_cut.py --dry-run`: READY_DRY_RUN (0 secrets, 0 leaks, 0 CP2 phrases) |
| ML v3 артефакты, РЕЧ-22, вероятностный лёд, GPR и ДЗЗ | PASS | v3 bundle (4240 KB), 33 CSV sha256 verified, `serving_eval_2026` (7/7 segments in 90% CI), scrubber (1.84 MB) OK; 140/140 ML tests PASS |
| Инварианты солвера, Newsvendor τ* и стресс-тесты | PASS | 0 groundings, 100% Cat-1 411-FZ, wind setdown & non-hydro stress verified; 204 passed, 1 skipped, 0 failed |
| API 404/422, OpenAPI 3.1, CSV-контракт и `/validate-contract` | PASS | 32 routes, 0 empty schemas, CSV 12-col sync (`PARTIAL_LOAD` + `DEFERRED`), validator round-trip 11/11 OK |
| Актуальность предрасчёта и UI Visual Audit | PASS | `precompute.py --check` PASS; `test_ui_visual_audit.py` 7/7 PASS |
