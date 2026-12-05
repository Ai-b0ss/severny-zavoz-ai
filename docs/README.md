# Документация проекта

Единый навигатор по подтверждённым материалам проекта (кейс ГК Т1, 411-ФЗ).

## Для жюри и защиты
- [`for-jury.md`](for-jury.md) — краткий обзор решения, ключевые цифры и воспроизводимость за 60 секунд
- [`TEAM_QA_CHEATSHEET.md`](TEAM_QA_CHEATSHEET.md) — ответы на острые технические, экономические и регуляторные вопросы Q&A
- [`QA_BUSINESS_15.md`](QA_BUSINESS_15.md) — 15 бизнес- и регуляторных вопросов Т1 (on-prem 187-ФЗ КИИ, 2 кошелька, бенчмарки нейросимволического AI 2026, суверенный стек)
- [`ACCEPTANCE_REPORT.md`](ACCEPTANCE_REPORT.md) — сводка приёмочных гейтов и проверок
- [`REQUIREMENT_MATRIX.md`](REQUIREMENT_MATRIX.md) — матрица соответствия критериям кейса ГК Т1
- [`organizer-clarifications.md`](organizer-clarifications.md) — фиксация официальных уточнений организаторов и куратора

## Экономика и бизнес-ценность
- [`ECONOMICS_2_SCENARIOS.md`](ECONOMICS_2_SCENARIOS.md) — два сценария упреждения (14 и 21 сут) и два кошелька (К1 перевозчик + К2 бюджет)
- [`CORPORATE_ECONOMICS_LORP_ERP.md`](CORPORATE_ECONOMICS_LORP_ERP.md) — корпоративный контур ПАО «ЛОРП» и АО «ЕРП»
- [`roi-calculator.html`](roi-calculator.html) — интерактивный калькулятор окупаемости

## Данные, ДЗЗ и география
- [`DZZ_EVIDENCE_2026.md`](DZZ_EVIDENCE_2026.md) — реальные снимки **Sentinel-2 MNDWI** и **Sentinel-1 SAR** 2026 (Тура + Бар Яны), методика и замеры [`assets/dzz/`](assets/dzz/)
- [`GEO_REFERENCE_2026.md`](GEO_REFERENCE_2026.md) — географическая справка по участкам, перекатам и гидропостам
- [`evidence.md`](evidence.md) — реестр источников, метрики прогноза ML v3 и разметка `FACT_2026 / FACT_SENTINEL2_STAC / MODEL / ASSUMPTION`
- [`limitations.md`](limitations.md) — честные ограничения модели и дорожная карта Пилота 2027

## Архитектура, контракты и ADR
- [`architecture.md`](architecture.md) — системная архитектура (ML v3 + единый HiGHS LP + FastAPI + офлайн React 19 SPA)
- [`../CONTRACT.md`](../CONTRACT.md) — контракт REST и данных
- [`data-flow.html`](data-flow.html) — схема потоков данных
- [`integration-contract.md`](integration-contract.md) — контракт интеграции (`fgis_write_back = false`, `0` ПДн по 152-ФЗ)
- [`glossary.md`](glossary.md) — словарь отраслевых терминов (411-ФЗ, ТПС, УКЦ, паузка, «мёртвый зазор»)
- [`api/openapi.json`](api/openapi.json) — актуальная спецификация REST API
- [`contracts/`](contracts/) — JSON Schema, Data Package и эталонные CSV-выгрузки (Якутия / Эвенкия)
- [`adr/`](adr/) — архитектурные решения (ADR 0001–0003)

Спецификация API: `api/openapi.json`. Текущий экономический предрасчёт: `../data/precomputed_2026.json`. Числа планировщика обновляются вместе с предрасчётом после изменения рабочего прогноза.
