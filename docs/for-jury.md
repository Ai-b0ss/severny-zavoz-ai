# Навигатор для жюри и технической проверки (100-балльная рубрика)

Быстрый путеводитель по репозиторию `severny-zavoz-ai` для предварительной технической проверки и оценки по 9 критериям кейса.

## Быстрый 100% офлайн-запуск и воспроизведение расчётов

```powershell
# 1. Воспроизвести предрасчёт ретроспективы 2026 и проверить инварианты
python scripts/precompute.py
pytest -v
python scripts/acceptance_gate.py

# 2. Запустить веб-прототип (FastAPI + 4 экрана UI + офлайн-карта MapLibre)
START_DEMO.cmd
# или вручную: uvicorn backend.main:app --host 127.0.0.1 --port 8000
# Интерфейс откроется на http://127.0.0.1:8000
```

## Карта соответствия критериям оценки

| # | Критерий рубрики | Балл | Ключевые файлы и маршруты для проверки |
| :-: | :--- | :-: | :--- |
| **1** | **Диагностика проблемы («Точка А»)** | 10 | [`docs/evidence.md`](evidence.md) (макроцифры 411-ФЗ, «ловушка средних» 93% vs 60–70%, план завоза, масштаб в 4 измерениях, Якутия и Эвенкия 2026), [`pitch/deck_v1.html`](../pitch/deck_v1.html) (Слайд 2) |
| **2** | **Заказчик, стейкхолдеры и KPI** | 10 | [`docs/CORPORATE_ECONOMICS_LORP_ERP.md`](CORPORATE_ECONOMICS_LORP_ERP.md) (якорный заказчик ПАО «ЛОРП», карта стейкхолдеров включая ГК «Росатом»/ЕМО, поставщиков ТЭР, РЖД, АЛБВВП, рег. координатора; таблица KPI «До → Пилот → Масштаб»; разделение 2 кошельков), [`pitch/deck_v1.html`](../pitch/deck_v1.html) (Слайд 3) |
| **3** | **Прогнозная модель (walk-forward ML)** | 15 | [`ml/train_forecast.py`](../ml/train_forecast.py) (обучение Ridge / GBR vs бейзлайн на рядах Open-Meteo/GloFAS 2015–2026, сплит train 2015–2024 / val 2025 / test 2026), [`ml/forecast_model.py`](../ml/forecast_model.py), [`ml/artifacts/`](../ml/artifacts/), `GET /api/regions/{region_id}/forecast`, UI Экран 1 |
| **4** | **Модель корректировки логистики** | 20 | [`solver/optimizer.py`](../solver/optimizer.py) (детерминированный физический каскадный солвер: инвариант осадки, мелкосидящая лихтеровка, приоритет 411-ФЗ, единый движок контрфактов), [`solver/models.py`](../solver/models.py), [`tests/`](../tests/), `POST /api/regions/{region_id}/reroute`, `POST /api/regions/{region_id}/counterfactuals`, UI Экран 2 |
| **5** | **Прототип и ретроспектива 2026** | 15 | [`scripts/precompute.py`](../scripts/precompute.py), [`data/precomputed_2026.json`](../data/precomputed_2026.json), `GET /api/regions/{region_id}/compare-2026`, UI Экран 3 (`http://127.0.0.1:8000`) |
| **6** | **Архитектура, данные и открытый контракт** | 10 | [`docs/integration-contract.md`](integration-contract.md), [`CONTRACT.md`](../CONTRACT.md), [`docs/data-flow.html`](data-flow.html), [`docs/api/openapi.json`](api/openapi.json), [`docs/contracts/`](contracts/), [`docs/adr/`](adr/), `GET /api/regions/{region_id}/export-contract`, `GET /api/regions/{region_id}/export-csv`, `POST /api/validate-contract`, UI Экран 4 |
| **7** | **Пилот 2027, 2 сценария и нацпроекты** | 10 | [`docs/ECONOMICS_2_SCENARIOS.md`](ECONOMICS_2_SCENARIOS.md) (2 кошелька, Базовый и Осторожный сценарии, Expected Value 3–5 лет, план No-Go, все 7 нормативных привязок РФ), [`docs/roi-calculator.html`](roi-calculator.html), [`docs/limitations.md`](limitations.md) |
| **8** | **Питч и защита** | 5 | [`pitch/deck_v1.html`](../pitch/deck_v1.html) (автономный HTML / экспорт PDF), [`pitch/speaker_script_4m30s.md`](../pitch/speaker_script_4m30s.md), [`docs/QA_BATTLE_CARD.md`](QA_BATTLE_CARD.md) |
| **9** | **Дополнительные баллы** | 5 | 2 региона на едином коде ([`data/regions_2026.json`](../data/regions_2026.json), [`docs/adr/0003-dual-region-dzz-evenkia.md`](adr/0003-dual-region-dzz-evenkia.md)), открытая компенсация архивных гидропостов Эвенкии (`Open-Meteo Flood / GloFAS` + честная дорожная карта ДЗЗ), связка «прогноз → оптимизатор» + контрфакты, офлайн-ГИС ([`data/geo/`](../data/geo/), `GET /api/regions/{region_id}/geo`) |

## Полная трассировка и прозрачность
- Матрица соответствия требованиям: [`docs/REQUIREMENT_MATRIX.md`](REQUIREMENT_MATRIX.md)
- Свод уточнений организаторов и экспертов: [`docs/organizer-clarifications.md`](organizer-clarifications.md)
- Ограничения и реестр допущений (`ASSUMPTION`): [`docs/limitations.md`](limitations.md)
