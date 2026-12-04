# Архитектура

Открытые гидрометеоданные Open-Meteo / GloFAS (2015–2026) + универсальный конфиг `data/regions_2026.json` → walk-forward ML (`ml/train_forecast.py` → `ml/artifacts/` → `ml/forecast_model.py`) → детерминированный каскадный оптимизатор с физикой осадки, лихтеровкой, 411-ФЗ и единым counterfactual-движком (`solver/optimizer.py`, `solver/models.py`) → FastAPI (`backend/main.py`) → 4 офлайн-экрана (`frontend/`, локальные MapLibre GL JS и ECharts) + открытый экспорт Shadow Mode (`OpenAPI 3.1`, `JSON Schema`, `CSV UTF-8 BOM`, `POST /api/validate-contract`).
