# Матрица трассировки требований (`REQUIREMENT_MATRIX.md`)

Паттерн команды ITAM (`digital-mechanic`). Связывает каждый пункт финального ТЗ (`Кейс_2_Северный_завоз_корректировка_логистики.docx`), Слайда 11 и 6 ответов Елизаветы с конкретным файлом, тестом и статусом готовности.

| ID | Источник требования | Суть требования (баллы) | Реализация в репозитории | Проверка / Тест | Статус |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **R01** | Слайд 11, ТЗ §6 | Диагностика проблемы 2026 (10 б.) | `docs/evidence.md`, `pitch/deck_v1.html` (Слайд 2) | `acceptance_gate.py` | **PASS** |
| **R02** | Слайд 11 + Ответ #2 | Корпоративный заказчик (ПАО «ЛОРП» / АО «ЕРП»), сила влияния, диспетчер, метрики флота (10 б.) | `docs/CORPORATE_ECONOMICS_LORP_ERP.md`, `docs/ECONOMICS_2_SCENARIOS.md`, Слайд 3 | `acceptance_gate.py` + Issue `#13` (вывод в UI) | **PARTIAL (CP1)** |
| **R03** | Слайд 11 + Ответ #3 | Обученная прогнозная модель на открытых данных (вода, лёд, окна, риск + MAE/NSE/AUC) (15 б.) | `ml/fetch_open_data.py`, `ml/forecast_model.py` | Issues `#1`, `#6` (Ярослав) | **IN_PROGRESS (CP1)** |
| **R04** | Ответ Елизаветы #3 | Явная взаимосвязь `ml/forecast_model.py → solver/optimizer.py` | `CONTRACT.md`, Issue `#12` | Issue `#12` (Артём) | **IN_PROGRESS (CP1)** |
| **R05** | Слайд 11, ТЗ §6 | Модель корректировки: осадка 290/220, 411-ФЗ 1–2 кат., лихтеровка, зимник, авиа + объяснения (20 б.) | `solver/optimizer.py`, `tests/test_invariants.py` | Issues `#2`, `#7` (Артём: TEN-MILP `highspy` + 4 контрфакта) | **IN_PROGRESS (CP1)** |
| **R06** | Слайд 11, Ответ #5 | Прототип + ретроспектива 2026 «Было / Стало» на 2 регионах (Якутия + Эвенкия) (15 б.) | `backend/main.py`, `frontend/`, `data/geo/*.geojson`, `scripts/precompute.py` | Issues `#3`, `#8` (Семён: MapLibre + ECharts) | **IN_PROGRESS (CP1)** |
| **R07** | Слайды 8, 10 + Ответ #1 | Автономная архитектура (без ФГИС/«ГосТех»), состав/формат/частота обмена (10 б.) | `CONTRACT.md`, `docs/data-flow.html`, `docs/contracts/` (CSV UTF-8 BOM, Frictionless, JSON Schema) | `test_solver.py` + `acceptance_gate.py` | **PASS** |
| **R08** | Слайд 11 | Пилот Shadow Mode + эффект в 2 сценариях ±20% + нацпроекты РФ (10 б.) | `docs/ECONOMICS_2_SCENARIOS.md`, `docs/CORPORATE_ECONOMICS_LORP_ERP.md` | `acceptance_gate.py` (обновить цифры после TEN-MILP) | **PASS (v1)** |
| **R09** | Слайд 10 + Ответ #6 | Не выдавать допущения за факты (`FACT_2026 / MODEL / ASSUMPTION`) | `docs/limitations.md`, `docs/evidence.md`, `solver/models.py` | `test_solver.py` + `acceptance_gate.py` | **PASS** |
| **R10** | Слайд 11 + Чайников | Питч 4:30 (1 спикер), PDF + single HTML, 4 экрана без живого демо (5 б.) | `pitch/deck_v1.html`, `pitch/speaker_script_4m30s.md`, `docs/QA_BATTLE_CARD.md`, `scripts/capture_screens.py` | Issues `#9`, `#11` (скрины Сб вечер + репетиции) | **PASS (v1)** |
