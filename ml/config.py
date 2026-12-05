from pathlib import Path

SEED = 42
QUANTILES = (0.01, 0.02, 0.05, 0.10, 0.50)
CDF_EXTRA_QUANTILES = (0.25, 0.75, 0.90)
H_DAYS = 14
DECADE_WINDOWS = ((15, 24), (25, 34), (35, 44), (45, 54), (55, 60))
SEASON_ISSUE_MMDD = "04-15"
OPEN_WATER_MMDD = ("05-01", "10-31")
TRAIN_START = "1984-01-01"
CV_TEST_YEARS = range(2012, 2026)
TEST_YEAR = 2026
RATING_B_PRIOR = 0.40  # ASSUMPTION: rating-curve exponent H ~ Q^b.

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
POINTS_DIR = DATA_DIR / "raw_cache" / "points"
BULLETIN_DIR = DATA_DIR / "raw_cache" / "lena_bulletins"
ARTIFACTS_DIR = ROOT / "ml" / "artifacts"
