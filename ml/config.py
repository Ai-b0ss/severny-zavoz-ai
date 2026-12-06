import os
from pathlib import Path

SEED = 42
SERVING_CANDIDATES = ("climatology", "persistence", "linear", "histgbr")
QUANTILES = (0.01, 0.02, 0.05, 0.10, 0.50)
CDF_EXTRA_QUANTILES = (0.25, 0.75, 0.90)
H_DAYS = 14
DECADE_WINDOWS = ((15, 24), (25, 34), (35, 44), (45, 54), (55, 60))
SEASON_ISSUE_MMDD = "04-15"
OPEN_WATER_MMDD = ("05-01", "10-31")
# ASSUMPTION: климатологическое начало безлёдного периода (вскрытие) по рекам для сезонного слоя:
# - Яна: 01.06 (медиана вскрытия NSIDC G01187 ст. Юбилейная, n=47: 01.06; navigation_start_date 05.06);
# - Индигирка: 01.06 (медиана вскрытия NSIDC G01187 ст. Воронцово, n=55: 03.06; принято 01.06 для рек Якутии);
# - Нижняя Тунгуска: 20.05 (navigation_start_date Эвенкии в data/regions_2026.json, весенняя экспедиция ЕРП 20.05.2026).
SEASON_BREAKUP_MMDD = {
    "Яна": "06-01",
    "Индигирка": "06-01",
    "Нижняя Тунгуска": "05-20",
}
SEASON_RECESSION_CONSECUTIVE_DAYS = 7
TRAIN_START = "1997-01-01"
CV_TEST_YEARS = range(2012, 2026)
TEST_YEAR = 2026
RATING_B_PRIOR = 0.40  # ASSUMPTION: rating-curve exponent H ~ Q^b.

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
POINTS_DIR = DATA_DIR / "inputs" / "points"
BULLETIN_DIR = DATA_DIR / "inputs" / "lena_bulletins"
DEFAULT_ARTIFACTS_DIR = ROOT / "ml" / "artifacts"
# Sprint 4B: изолированный staging-каталог для job model_training (задаётся только backend-воркером
# дочернему процессу обучения/валидации; по умолчанию — активные артефакты).
ARTIFACTS_DIR = Path(os.environ["SZ_ML_ARTIFACTS_DIR"]) if os.environ.get("SZ_ML_ARTIFACTS_DIR") else DEFAULT_ARTIFACTS_DIR

# ASSUMPTION: недельная подвыборка для подбора ограничивает время обучения.
TUNING_DATE_STEP = 7
# ASSUMPTION: дневная подвыборка по 3 дня для финального обучения уменьшает бандл.
TRAIN_DATE_STEP = 3
MAX_TUNING_TRIALS = 30
DEPTH_CALIBRATION_START = "2026-08-01"
DEPTH_CALIBRATION_MIN_PAIRS = 30
DEPTH_CALIBRATION_HORIZON_BUCKETS = ((1, 3), (4, 7), (8, 14))
DEPTH_ANCHOR_MAX_AGE_DAYS = 3
# ASSUMPTION: последний факт бюллетеня переносится вперёд не дольше 45 сут (самый длинный разрыв 2026 — 36 сут);
# перенос учитывает изменение расхода по кривой участка. Старше — синтетика по кривой.
ANCHOR_CARRY_MAX_AGE_DAYS = 45
OPTUNA_TOTAL_TIMEOUT_SECONDS = 6900
MIN_TUNED_RELATIVE_IMPROVEMENT = 0.01
MODEL_TREES = 80
FAST_MODEL_TREES = 30
MODEL_MAX_DEPTH = 4
MODEL_LEARNING_RATE = 0.06
# ASSUMPTION: четыре потока на небольшую модель быстрее, чем 15 из-за накладных расходов.
DEFAULT_MODEL_THREADS = 4
RATING_SHRINKAGE_OBSERVATIONS = 30
# ASSUMPTION: физически допустимый интервал показателя H~Q^b.
RATING_B_MIN = 0.0
RATING_B_MAX = 1.5
RATING_HUBER_EPSILON = 1.35
FREEZE_FDD_THRESHOLD = 40.0
# ASSUMPTION: выигрыш LOYO меньше 5% слишком мал для выбора сезонной модели.
MIN_SEASONAL_SKILL = 0.05
ALL_QUANTILES = tuple(sorted(set(QUANTILES + CDF_EXTRA_QUANTILES)))
LINEAR_MAX_SAMPLES = 5000
LINEAR_REGULARIZATION = 0.02
HIST_MAX_LEAVES = 15
HIST_L2_REGULARIZATION = 1.0
LIGHTGBM_NUM_LEAVES = 15
LIGHTGBM_MIN_CHILD_SAMPLES = 40
XGBOOST_SUBSAMPLE = 0.8
XGBOOST_COLSAMPLE = 0.9
CATBOOST_L2_LEAF_REG = 5.0
CLASSIFIER_TREES = 50
CLASSIFIER_MAX_DEPTH = 4
CLASSIFIER_LEARNING_RATE = 0.06
FREEZE_RIDGE_ALPHA = 10.0
SEASON_RIDGE_ALPHA = 20.0
CDF_MIN_PROBABILITY = 0.001
CDF_MAX_PROBABILITY = 0.999
