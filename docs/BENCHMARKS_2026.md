# Severny Zavoz AI — Reproducible Benchmarks & Verification Report (2026)

> **Auditability & Zero-Fabrication Guarantee:** Every metric in this document is measured directly from deterministic, offline runs of `scripts/run_benchmarks.py`, `scripts/benchmark_solver.py`, `python -m ml.evaluate_serving`, `scripts/verify_pitch_numbers.py --strict`, and `pytest` on real ERA5 / GloFAS cached station series (`data/inputs/points/`, `data/raw_cache/*_2015_2026.csv`), real RECH-22 bulletins (`data/inputs/lena_bulletins/`), real Sentinel-1 SAR / Sentinel-2 STAC artifacts (`data/sentinel_*.json`, `data/geo/*_shoals_sar.geojson`), and the real SciPy HiGHS LP/MILP solver. Zero hardcoded or synthetic target metrics are used.

---

## 0. Fused Production Release — ML v3 + Causal Newsvendor ($\tau^*$) + Extended Physics & Probabilistic Suite

The production branch fuses pure-sklearn **ML v3** (28 hydro points `1996–2026`, real RECH-22 bulletins, strictly `1–14d` daily quantile trajectories `p01–p25, p50`, hierarchical per-segment causal online calibration, causal bar `AR(1)` mean reversion and `0.15` RECH-22 decade blend) with the **100% Symmetric Rolling-Horizon ADP + Causal Newsvendor risk quantile $\tau^*$** (`solver/rolling.py`, `solver/lp_engine.py`) and preserves 100% of the **Probabilistic Ice Closure (`ml/ice_model.py`)**, **Ice Road Readiness (`ml/ice_road_model.py`)**, **Storm Downtime Risk (`ml/storm_risk.py`)**, **GPR Benchmark (`ml/gpr_benchmark.py`)**, **Sentinel 14d DZZ Assimilation (`ml/dzz_assimilation.py`)**, and **Estuarine Wind Setdown & Non-Hydro Stress (`backend/stress_test.py`)** modules below.

### 0.1 Fused ML v3 + Probabilistic / Stress Live Verification Summary

| Suite / Module | Scope & Zero-Leakage Gate | Verified Live Metrics |
|---|---|---|
| **ML v3 RECH-22 Serving (`python -m ml.evaluate_serving`)** | Aug–Sep 2026 real bulletins (`n = 4,312`, 10 weeks, censored `>N cm` excluded; future-mutation invariance PASS) | **`7/7` Yakutia segments consistent in 90% weekly bootstrap** on `p05` (`7.33%`, CI `4.15–10.97%`), `p10` (`11.69%`, CI `7.46–16.24%`) & `p25` (`24.70%`, CI `16.90–32.37%`); `MAE_p50 = 37.76 cm`, `bias = +4.24 cm`, `pinball p05/p10/p25/p50 = 5.86 / 9.79 / 16.84 / 18.88 cm`, `miss290 = 3 (0.07%)` |
| **ML v3 Offline Bulletin & GloFAS Holdout (`ml/artifacts/metrics_report.json`)** | Aug–Sep 2026 bulletins (`n = 3,674`), ALBVVP decade (`110` windows), GloFAS 2026 (`n = 23,338`), Evenkia 14d (`n = 122`) | RECH-22 `MAE = 38.77 cm` vs `42.99 cm` persistence; vs official decade `21.28` vs `26.09 cm` (`−18.4%`); GloFAS `pinball_mean = 0.0712`, `MAE_p50 = 0.2875 logQ`, CDF `ROC-AUC = 0.9774` (`Brier = 0.0449`); Evenkia 14d `MAE = 20.10 cm`, `RMSE = 28.09 cm`, **`NSE = +0.7739`**, `p05 = 97.54%`, `p02 = 100.0%` |
| **Probabilistic Ice Closure (`ml/ice_model.py`)** | Monotone ERA5 FDD LogReg, right-censored 2026 excluded (`72`), zero-leakage test PASS | CV `2021–2025` (`n = 3,296`): `Brier = 0.0603`, `ECE = 0.0247`, `ROC-AUC = 0.9759`; Holdout `2026` (`n = 592`): **`Brier = 0.0213`** (`BSS = +21.35%` vs static), `ECE = 0.0471`, **`ROC-AUC = 0.9979`** |
| **GPR Benchmark (`ml/gpr_benchmark.py`)** | `2.24**2 * RBF(length_scale=15.9) + WhiteKernel(noise_level=0.22)` (`n_train = 900`, Holdout 2026 `n = 366`) | Overall `MAE = 30.12 cm`, `RMSE = 38.31 cm`, `NSE = +0.7715` (Yakutia `+0.7441`, Evenkia `+0.4481`), raw `p05 = 96.45%`, conformal `p05 = 98.36%` |
| **Sentinel 14d DZZ Assimilation (`ml/dzz_assimilation.py` on ML v3)** | Evenkia 2026 (`n = 122`, 4 real S1/S2 scenes, `112` assimilated, opt-in `apply_dzz_assimilation = False`) | ML v3 WITHOUT DZZ: `MAE = 20.10 cm`, `RMSE = 28.09 cm`, `NSE = +0.7739`; WITH opt-in DZZ: `MAE = 38.35 cm`, `RMSE = 42.86 cm`, `NSE = +0.4736` (honest finding confirming opt-in `False` default; `pre_sentinel_zero_leakage_delta_cm = 0.0`) |
| **Causal 14d Retrospective (`solver/rolling.py` + Symmetric ADP + Newsvendor $\tau^*$)** | Full-season daily LP vs identical same-engine Status Quo 2026 (`2026-06-05` Yakutia / `2026-05-20` Evenkia; 100% symmetric ADP, 0 leakage, 0 unmet Cat-1, 0 groundings) | **Yakutia** ($\tau^*=0.3835$): **`+170.25M ₽`** (K1 `+46.59M`, K2 `+123.67M`, `-188.62d` idle, `18` vs `27` fl, `27` vs `51` fails); **Evenkia** ($\tau^*=0.2957$): **`+73.70M ₽`** (K1 `+21.55M`, K2 `+52.15M`, `-102.60d` idle, `0` fails vs `6`, `0` fl); **Total: `+243.95M ₽`** (2.28× vs `+106.81M ₽`; Stress −20%: **`+195.16M ₽`**). Sensitivity (`40` HiGHS LP solves): Yakutia `p50 = 11.82 ms` (`p95 = 12.61 ms`), Evenkia `p50 = 7.47 ms` (`p95 = 8.71 ms`) |

---

## Historical Pre-Merge Baseline Suite Archive (ML v2 + Extended Physics Reference Run)

- **Run Timestamp (UTC):** `2026-12-05T19:11:35Z`
- **Runtime Environment:** Windows 10/11 (PowerShell 5.1), Python `3.13.9`, `scikit-learn 1.7.2`, `scipy` (HiGHS MILP), `numpy`, `fastapi`, `httpx`
- **End-to-End `scripts/run_benchmarks.py` Wall Time:** `114.626 s` (all 6 suites, schema `2.0.0`)
- **Strict Pitch & Docs Parity (`scripts/verify_pitch_numbers.py --strict`):** `234/234` checks passed (`100.00%`, `0` drift)
- **Verification Gate (`pytest`, 6 suites):** `69 passed in 39.87s` (`0` failed)

---

## 1. ML Model Comparison on Yakutia & Evenkia (Walk-Forward Holdout Test 2026)

### Split & Zero-Leakage Protocol
- **Training Window:** `2015–2024` (`n_train = 3,660` open-water station-days across `yana_nizhneyansk`, `indigirka_belaya_gora`, `evenkia_tura`)
- **Validation / Conformal Calibration Window:** `2025` (`n_val = 366`) — all split-conformal and CQR shifts calibrated strictly on `2025`
- **Untouched Holdout Test Window:** `2026` (`n_test = 366`: Yakutia `n = 244`, Evenkia `n = 122`)
- **Artifact Reproduction Check (`ml/artifacts/metrics_walkforward.json`):** `exact_match = True` (Yakutia NSE `+0.7591`, Evenkia NSE `+0.4439`)
- **Suite Runtime:** `92.355 s`

### 1.1 Yakutia (`yakutia_2026`, `n = 244` — Yana & Indigirka)

| Model | MAE (cm) | RMSE (cm) | NSE | ROC-AUC | Brier | p05 Cov | Fit (ms) | Predict (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence (last known level) | 53.75 | 67.67 | +0.2152 | 0.9559 | 0.1047 | 1.0000 | 0.0 | 0.05 |
| Seasonal Climatology (train ≤2024 DOY) | 51.97 | 65.57 | +0.2633 | 0.8974 | 0.1370 | 1.0000 | 0.0 | 0.05 |
| Ridge + LogReg (34 causal features) | 31.87 | 39.75 | +0.7292 | 0.9855 | 0.0533 | 1.0000 | 5.6 | 0.42 |
| HistGBDT (Quantile CQR p05) | 30.04 | 38.01 | +0.7524 | 0.9727 | 0.0617 | 1.0000 | 2737.9 | 10.90 |
| GradientBoosting (GBR + GBC) | 31.33 | 39.32 | +0.7351 | 0.9619 | 0.0627 | 1.0000 | 4382.7 | 0.87 |
| RandomForest (200 trees, depth 8) | 30.55 | 38.08 | +0.7515 | 0.9707 | 0.0598 | 1.0000 | 11804.7 | 21.46 |
| **Production Ensemble (Ridge+HGBR + CQR)** | **30.14** | **37.49** | **+0.7591** | **0.9825** | **0.0565** | **1.0000** | **2743.6** | **11.32** |
| **GPR (`Constant*RBF + WhiteKernel`, μ±1.96σ)** | **30.00** | **38.64** | **+0.7441** | n/a | n/a | **0.9795** *(CQR: 1.0000)* | **1720.1** | **18.40** |

### 1.2 Evenkia (`evenkia_2026`, `n = 122` — Lower Tunguska / Tura)

| Model | MAE (cm) | RMSE (cm) | NSE | ROC-AUC | Brier | p05 Cov | Fit (ms) | Predict (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence (last known level) | 55.23 | 79.83 | −2.1401 | 0.7966 | 0.1639 | 0.8689 | 0.0 | 0.05 |
| Seasonal Climatology (train ≤2024 DOY) | 35.38 | 46.48 | −0.0646 | 0.7687 | 0.2044 | 1.0000 | 0.0 | 0.05 |
| Ridge + LogReg (34 causal features) | 28.98 | 36.15 | +0.3561 | 0.9030 | 0.1128 | 0.9426 | 5.6 | 0.42 |
| HistGBDT (Quantile CQR p05) | 25.64 | 33.66 | +0.4417 | 0.8654 | 0.1209 | 0.9262 | 2737.9 | 10.90 |
| GradientBoosting (GBR + GBC) | 27.22 | 36.01 | +0.3611 | 0.8669 | 0.1195 | 0.9426 | 4382.7 | 0.87 |
| RandomForest (200 trees, depth 8) | 27.06 | 35.97 | +0.3623 | 0.8702 | 0.1378 | 0.9672 | 11804.7 | 21.46 |
| **Production Ensemble (Ridge+HGBR + CQR)** | **25.75** | **33.59** | **+0.4439** | **0.8814** | **0.1134** | **0.9262** | **2743.6** | **11.32** |
| **GPR (`Constant*RBF + WhiteKernel`, μ±1.96σ)** | **26.99** | **33.47** | **+0.4481** | n/a | n/a | **0.9344** *(CQR: 0.9508)* | **1720.1** | **18.40** |

### 1.3 Overall Pooled Holdout (`overall`, `n = 366`)

| Model | MAE (cm) | RMSE (cm) | NSE | ROC-AUC | Brier | p05 Cov | Latency (ms/sample) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence | 54.24 | 71.95 | +0.2849 | 0.8985 | 0.1244 | 0.9563 | 0.0001 |
| Seasonal Climatology | 46.44 | 59.89 | +0.5047 | 0.8563 | 0.1594 | 1.0000 | 0.0001 |
| Ridge + LogReg | 30.90 | 38.59 | +0.7943 | 0.9538 | 0.0732 | 0.9809 | 0.0011 |
| HistGBDT | 28.58 | 36.62 | +0.8148 | 0.9297 | 0.0815 | 0.9754 | 0.0298 |
| GradientBoosting (GBR+GBC) | 29.96 | 38.25 | +0.7980 | 0.9253 | 0.0817 | 0.9809 | 0.0024 |
| RandomForest | 29.39 | 37.39 | +0.8069 | 0.9270 | 0.0858 | 0.9891 | 0.0586 |
| **Production Ensemble (Ridge+HGBR + CQR)** | **28.68** | **36.24** | **+0.8186** | **0.9439** | **0.0755** | **0.9754** | **0.0309** |
| **GPR (`Constant*RBF + WhiteKernel`)** | **28.99** | **37.00** | **+0.8110** | n/a | n/a | **0.9645** *(CQR: 0.9836)* | **0.0503** |

### 1.4 Gaussian Process Regressor (`ml/gpr_benchmark.py`) Diagnostics

Exact GPR scales as $O(N^3)$, so deterministic uniform chronological stride subsampling (`max_train_samples = 900`, `random_seed = 42`, zero future leakage) is applied to the sorted training matrix.

| Split | `n_train_used / total` | Fitted Kernel | LML | Fit (ms) | Predict (ms) | Region | MAE (cm) | RMSE (cm) | NSE | Raw p05 Cov | Conformal p05 Cov | PI95 Cov (`μ±1.96σ`) | Mean σ (`log_q`) | Mean PI95 Width (cm) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary (`train ≤2024`, `val 2025`, `test 2026`) | 900 / 3660 | `2.24**2 * RBF(length_scale=15.9) + WhiteKernel(noise_level=0.22)` | −675.9222 | 1720.07 | 18.40 | Yakutia | 30.00 | 38.64 | +0.7441 | 0.9795 | 1.0000 | 1.0000 | 0.4345 | 202.80 |
| Primary (`train ≤2024`, `val 2025`, `test 2026`) | 900 / 3660 | `2.24**2 * RBF(length_scale=15.9) + WhiteKernel(noise_level=0.22)` | −675.9222 | 1720.07 | 18.40 | Evenkia | 26.99 | 33.47 | +0.4481 | 0.9344 | 0.9508 | 0.9262 | 0.4327 | 126.01 |
| Primary (`train ≤2024`, `val 2025`, `test 2026`) | 900 / 3660 | `2.24**2 * RBF(length_scale=15.9) + WhiteKernel(noise_level=0.22)` | −675.9222 | 1720.07 | 18.40 | Overall | 28.99 | 37.00 | +0.8110 | 0.9645 | 0.9836 | 0.9754 | 0.4339 | 177.20 |
| Expanding (`train ≤2025`, `test 2026`) | 900 / 4026 | `1.77**2 * RBF(length_scale=11.6) + WhiteKernel(noise_level=0.219)` | −694.2500 | 2445.59 | 19.58 | Yakutia | 31.41 | 40.44 | +0.7204 | 0.9918 | n/a | 0.9959 | 0.4380 | 203.68 |
| Expanding (`train ≤2025`, `test 2026`) | 900 / 4026 | `1.77**2 * RBF(length_scale=11.6) + WhiteKernel(noise_level=0.219)` | −694.2500 | 2445.59 | 19.58 | Evenkia | 27.99 | 35.05 | +0.3838 | 0.9344 | n/a | 0.9262 | 0.4355 | 124.09 |
| Expanding (`train ≤2025`, `test 2026`) | 900 / 4026 | `1.77**2 * RBF(length_scale=11.6) + WhiteKernel(noise_level=0.219)` | −694.2500 | 2445.59 | 19.58 | Overall | 30.27 | 38.73 | +0.7934 | 0.9727 | n/a | 0.9727 | 0.4372 | 177.15 |

> **Engineering Takeaway:** GPR matches the production ensemble closely on Evenkia NSE (`+0.4481` vs `+0.4439`) and Yakutia MAE (`30.00` vs `30.14 cm`) with well-calibrated Gaussian uncertainty (`PI95 = 97.54%` overall, conformalized `p05 = 95.08%` on Evenkia), while the production `Ridge + HistGBR + CQR` ensemble achieves stronger overall NSE (`+0.8186` vs `+0.8110`), lower overall RMSE (`36.24` vs `37.00 cm`), faster batch inference (`11.32` vs `18.40 ms`), and trains on all `3,660` samples without $O(N^3)$ subsampling.

### 1.5 Evenkia NSE Investigation (5-Fold Walk-Forward CV 2021–2025 → Untouched Test 2026)

| Candidate Architecture | CV5 Evk NSE | CV5 Yak NSE | Test 2026 Evk NSE | Test 2026 Evk MAE (cm) | Test 2026 Yak NSE | Test 2026 Evk p05 Cov |
|---|---:|---:|---:|---:|---:|---:|
| Production (`34f`, level target, additive CQR) | +0.2769 | +0.6786 | +0.4439 | 25.75 | +0.7591 | 0.9262 |
| Cand A: Delta-target `y - lq0` (`34f`) | +0.3614 | +0.6843 | +0.4143 | 26.48 | +0.7580 | 0.9262 |
| Cand B: Delta-target + 12 hydro/basin/API (`46f`) | +0.4105 | +0.7074 | +0.4319 | 26.37 | +0.7557 | 0.9180 |
| Cand C: Depth-Ratio Delta + 12 hydro/basin/API (`46f`) | +0.4509 | +0.7036 | +0.4682 | 25.49 | +0.7629 | 0.9180 |
| Cand C+: Cand C + Pheno q10/q90 + basin-std CQR (`46f`) | +0.4509 | +0.7036 | +0.4682 | 25.49 | +0.7629 | 0.9672 |
| Cand D: Delta-target + hydro/basin/API + phenology (`46f`) | +0.4749 | +0.6950 | +0.4609 | 26.09 | +0.7694 | 0.9672 |

---

## 2. Probabilistic Ice Closure Model (`ml/ice_model.py`, `P(ice_closure <= t)`)

- **Model Method:** `PROBABILISTIC_ERA5_FDD_THERMAL_LOGREG` (monotone-constrained L2 logistic regression fitted via convex L-BFGS-B; positive weights guarantee $P(\text{closure} \le t_1) \le P(\text{closure} \le t_2)$ for $t_1 < t_2$ and higher cumulative FDD / colder air strictly increases freeze probability)
- **Objective Freeze-Up Onset Definition:** First autumn day (Sep–Nov) where the 7-day rolling mean ERA5 2m air temperature drops to $\le -2.0\,^\circ\text{C}$
- **Horizons:** `{+7d, +14d, +21d, +30d}` *(Note: `+21d/+30d` in `ice_model` are seasonal thermal FDD freeze-up climatology horizons based on ERA5 cumulative freezing degree-days and DOY climatology; the operational hydrological water-level forecast and MILP rerouting horizon remain strictly **`<= 14 days`**.)*
- **Zero-Leakage Guarantees:** Station freeze-up climatologies fit strictly on `years <= max_train_year`; all thermal features (`fdd_cum_h`, `neg_temp_min_7d`, `neg_temp_mean_14d`, `cooling_trend_7d`, `target_doy_rel`, `horizon_norm`, `clim_logit`) computed strictly on ERA5 dates $\le t_0$; `72` right-censored 2026 samples whose target date exceeds cached ERA5 horizon (`2026-10-15`) without observed freeze-up are explicitly excluded (never imputed).
- **Fitted Monotone Weights (`train <= 2025`, `n = 7,336`):** `clim_logit = 3.4561`, `neg_temp_min_7d = 0.8979`, `horizon_norm = 0.6731`, `target_doy_rel = 0.6561`, `neg_temp_mean_14d = 0.3222`, `cooling_trend_7d = 0.1968`, `fdd_cum_h = 0.1057`, `bias = -2.6063`
- **Measured Latency:** `fit (train <= 2025) = 158.081 ms`, `predict (holdout 2026, n=592) = 0.270 ms`, full benchmark `1537.95 ms`

### 2.1 Chronological Walk-Forward & Holdout Performance

| Split | N (Excl. Right-Cens.) | Pos Rate | Brier | DOY Clim Brier | BSS vs Clim | Static Cal Brier | BSS vs Static Cal | ECE | Clim ECE | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Walk-Forward CV `2021–2025` | 3296 (0) | 0.3277 | **0.0603** | 0.0619 | **+0.0258** | 0.0850 | **+0.2902** | **0.0247** | 0.0287 | **0.9759** |
| Val `2025` (`train <= 2024`) | 588 (0) | 0.3673 | **0.0794** | 0.0954 | **+0.1679** | 0.1088 | **+0.2704** | **0.1110** | 0.1317 | **0.9940** |
| Holdout `2026` (`train <= 2024`) | 592 (72) | 0.2432 | **0.0196** | 0.0209 | **+0.0600** | 0.0270 | **+0.2739** | **0.0455** | 0.0532 | **0.9984** |
| **Holdout `2026` (`train <= 2025`)** | **592 (72)** | **0.2432** | **0.0213** | **0.0218** | **+0.0264** | **0.0270** | **+0.2135** | **0.0471** | **0.0510** | **0.9979** |

### 2.2 Per-Region & Per-Horizon Breakdown

| Breakdown Slice | N | Brier | DOY Clim Brier | BSS vs Clim | ECE | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| WF CV `2021–2025` — Yakutia | 2044 | 0.0388 | 0.0440 | +0.1177 | 0.0456 | 0.9940 |
| WF CV `2021–2025` — Evenkia | 1252 | 0.0954 | 0.0911 | −0.0466 | 0.0531 | 0.9433 |
| Holdout `2026` (`train <= 2025`) — Yakutia | 416 | 0.0218 | 0.0218 | −0.0012 | 0.0445 | 0.9987 |
| Holdout `2026` (`train <= 2025`) — Evenkia *(0 observed positives before 2026-10-15)* | 176 | 0.0199 | 0.0219 | +0.0913 | 0.0692 | n/a |
| Holdout `2026` (`train <= 2025`) — Horizon `+7d` | 159 | 0.0191 | 0.0191 | −0.0013 | 0.0326 | 0.9946 |
| Holdout `2026` (`train <= 2025`) — Horizon `+14d` | 152 | 0.0217 | 0.0212 | −0.0231 | 0.0653 | 0.9997 |
| Holdout `2026` (`train <= 2025`) — Horizon `+21d` | 145 | 0.0225 | 0.0229 | +0.0174 | 0.0644 | 1.0000 |
| Holdout `2026` (`train <= 2025`) — Horizon `+30d` | 136 | 0.0219 | 0.0246 | +0.1081 | 0.0484 | 0.9958 |

### 2.3 Calibration Curve Bins (10 Uniform Decile Bins)

| Prob Bin | WF CV Count | WF CV Pred Mean | WF CV Obs Freq | WF CV `|Gap|` | Holdout 2026 Count | Holdout 2026 Pred Mean | Holdout 2026 Obs Freq | Holdout 2026 `|Gap|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0.0, 0.1)` | 1884 | 0.0084 | 0.0101 | 0.0016 | 376 | 0.0091 | 0.0000 | 0.0091 |
| `[0.1, 0.2)` | 139 | 0.1475 | 0.2374 | 0.0900 | 31 | 0.1463 | 0.0323 | 0.1140 |
| `[0.2, 0.3)` | 91 | 0.2520 | 0.3187 | 0.0667 | 20 | 0.2362 | 0.0000 | 0.2362 |
| `[0.3, 0.4)` | 89 | 0.3479 | 0.5281 | 0.1802 | 12 | 0.3527 | 0.2500 | 0.1027 |
| `[0.4, 0.5)` | 67 | 0.4513 | 0.6418 | 0.1905 | 16 | 0.4500 | 0.2500 | 0.2000 |
| `[0.5, 0.6)` | 69 | 0.5533 | 0.6522 | 0.0989 | 10 | 0.5442 | 0.9000 | 0.3558 |
| `[0.6, 0.7)` | 76 | 0.6482 | 0.6711 | 0.0229 | 7 | 0.6395 | 1.0000 | 0.3605 |
| `[0.7, 0.8)` | 102 | 0.7498 | 0.7843 | 0.0345 | 10 | 0.7559 | 1.0000 | 0.2441 |
| `[0.8, 0.9)` | 118 | 0.8540 | 0.8644 | 0.0104 | 12 | 0.8523 | 1.0000 | 0.1477 |
| `[0.9, 1.0]` | 661 | 0.9813 | 0.9546 | 0.0267 | 98 | 0.9850 | 1.0000 | 0.0150 |

---

## 3. Sentinel DZZ Analytical Assimilation Ablation (`ml/dzz_assimilation.py`, 14-Day Horizon)

- **Target Corridor:** `evenkia_2026` / `evenkia_tura` (Lower Tunguska, archived hydropost status), open-water window `2026-06-01 .. 2026-09-30` (`n_eval_points = 122`, `n_assimilated_points = 112`)
- **Strict Provenance Tags:** `["FACT_SENTINEL1_SAR", "FACT_SENTINEL2_STAC"]`
- **Temporal Causality Enforced:** `True` (`acquisition_date <= as_of_date`; zero future scenes leaked)
- **Gating Verification:** `yakutia_live_monitored_14d_applied = False`, `evenkia_archived_7d_applied = False`, `pre_sentinel_zero_leakage_delta_cm = 0.0`
- **Benchmark Runtime:** `260.72 ms`

### 3.1 Real Assimilated Satellite Scenes on Disk (`n_scenes_used = 4`)

| Acquisition Date | Scene ID | Sensor | Provenance | Assimilation Mode |
|---|---|---|---|---|
| `2026-06-11` | `S2B_MSIL2A_20260611T050649_R019_T47WNM_20260611T071239` | Sentinel-2 L2A (MNDWI) | `FACT_SENTINEL2_STAC` | `high_water_channel_reference` |
| `2026-06-21` | `S1D_IW_GRDH_1SDV_20260621T234413_20260621T234438_003341_005DD6_rtc` | Sentinel-1 SAR RTC (VV/VH) | `FACT_SENTINEL1_SAR` | `bitemporal_reference_scene` |
| `2026-07-28` | `S2B_MSIL2A_20260728T045659_R119_T47WNM_20260728T104624` | Sentinel-2 L2A (MNDWI) | `FACT_SENTINEL2_STAC` | `bitemporal_width_area_leopold_maddock` |
| `2026-08-14` | `S1C_IW_GRDH_1SDV_20260814T234403_20260814T234428_008998_011DC1_rtc` | Sentinel-1 SAR RTC (VV/VH) | `FACT_SENTINEL1_SAR` | `sar_shoal_emergence_vv_vh` |

**Assimilated Quantitative Features (`sentinel_features_in_ml`, 15 indicators):**
`s2_mndwi_water_width_proxy_m`, `s2_mndwi_water_area_km2`, `s2_mndwi_water_pixel_ratio`, `s2_mndwi_width_change_pct`, `s2_mndwi_water_area_change_pct`, `s2_mndwi_exposed_shoals_km2`, `s2_bbox_cloud_cover_pct`, `s1_sar_shoals_count`, `s1_sar_total_shoal_area_km2`, `s1_sar_mean_local_contrast_db`, `s1_sar_max_contrast_db`, `s1_sar_mean_temporal_vv_delta_db`, `s1_sar_mean_vv_db`, `s1_sar_mean_vh_db`, `s1_sar_concurrent_s2_cloud_pct`.

### 3.2 Full Window & Causal Subwindow Ablation Results (WITHOUT DZZ vs WITH DZZ)

| Evaluation Window | N | Mode | MAE (cm) | RMSE (cm) | NSE | p05 Cov | p02 Cov | Mean p05 Width (cm) | Depth Bias (cm) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Full Season (Jun 1–Sep 30)** | **122** | **WITHOUT DZZ** | 25.751 | 33.593 | +0.4439 | 0.9262 | 0.9918 | 53.745 | −4.424 |
| **Full Season (Jun 1–Sep 30)** | **122** | **WITH DZZ** *(mean K=0.3640)* | **23.636** | **31.950** | **+0.4970** | 0.9180 | 0.9836 | 55.649 | **+2.009** |
| **Full Season Delta (With − Without)** | **122** | **Δ** | **−2.115** | **−1.643** | **+0.0531** | −0.0082 | −0.0082 | +1.904 | *(abs bias −2.415)* |
| Pre-Sentinel Causal (`Jun 1–10`) | 10 | WITHOUT / WITH DZZ | 64.428 / 64.428 | 66.511 / 66.511 | −2.2540 / −2.2540 | 0.5000 / 0.5000 | 0.9000 / 0.9000 | 64.712 / 64.712 | +64.428 / +64.428 *(Δ=0.000)* |
| Active Sentinel (`Jun 11–Sep 30`) | 112 | WITHOUT → WITH DZZ | 22.298 → **19.994** *(−2.304)* | 28.883 → **26.777** *(−2.106)* | +0.6001 → **+0.6564** *(+0.0563)* | 0.9643 → 0.9554 | 1.0000 → 0.9911 | 52.766 → 54.840 | −10.572 → **−3.564** |
| Bi-Temporal MNDWI + SAR (`Jul 28–Sep 30`) | 65 | WITHOUT → WITH DZZ | 11.967 → 13.358 *(+1.391)* | 14.309 → 15.783 *(+1.474)* | +0.7979 → +0.7542 *(−0.0437)* | 1.0000 → 1.0000 | 1.0000 → 1.0000 | 54.604 → **53.446** *(−1.158)* | −3.105 → **−1.824** |

> **Honest Assessment:** Across the full 2026 navigation season on archived Evenkia, causal Kalman DZZ assimilation improves 14-day depth MAE by **−2.115 cm**, RMSE by **−1.643 cm**, NSE by **+0.0531** (`+0.4439 → +0.4970`), and reduces absolute depth bias by **2.415 cm** (with exact `0.000` delta before the first Sentinel scene on Jun 11). During the late low-water bi-temporal window (`Jul 28–Sep 30`), assimilation reduces bias (`−3.105 → −1.824 cm`) and narrows the `p05` conformal band (`−1.158 cm`) at `100%` coverage, while slightly increasing point MAE (`+1.391 cm`) due to single-pass SAR/optical scene age lag.

---

## 4. Estuarine Wind Setdown & Non-Hydrological Disruption Stress Sweep

- **Physics Model (`solver/optimizer.py::compute_wind_setdown_cm`):** 1D steady-state shallow-water wind-stress balance $\Delta h = C_d \frac{\rho_a}{\rho_w}\frac{L_{\text{fetch}}}{g H} U^2 \max(0, \cos(\theta - \theta_{\text{offshore}}))$ clamped at `120 cm`, strictly `0 cm` for onshore winds and non-estuarine inland rivers.
- **Total Scenarios Verified:** `22` (`11` Yakutia + `11` Evenkia) via `backend.stress_test.run_stress_test`
- **Hard Invariant Gate:** `all_optimal = True`, `zero_groundings = True` (`0` groundings across all 22 scenarios), `all_cat1_100pct = True`, `max_mass_balance_error_tons = 0.0 t`
- **HiGHS MILP Solve Latency:** `min = 3.18 ms` | `p50 = 3.765 ms` | `mean = 3.916 ms` | `p95 = 4.932 ms` | `max = 5.00 ms` (suite runtime `1.663 s`)

### 4.1 Estuarine Bar Wind-Setdown Physics Response (cm)

| Region | Node ID | River | 0 m/s (180°) | 5 m/s (180°) | 10 m/s (180°) | 15 m/s (180°) | 20 m/s (180°) | 25 m/s (180°) | Onshore 20 m/s (0°) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `yakutia_2026` | `yana_bar` | Яна | 0 | 7 | 26 | 59 | 105 | 120 | 0 |
| `yakutia_2026` | `indigirka_bar` | Индигирка | 0 | 8 | 32 | 72 | 120 | 120 | 0 |
| `evenkia_2026` | `evenkia_tura` | Нижняя Тунгуска | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### 4.2 Yakutia (`yakutia_2026`) Wind Setdown & Non-Hydrological Stress Sweep

| Scenario | Max Wind Setdown (cm) | Cost (M ₽) | Δ Cost (M ₽) | River (t) | Lighterage (t) | Winter Road (t) | Aviation (t / fl) | Unmet Cat 2 (t) | Groundings | Solve (ms) | Status Badge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (0 stress) | 0 | 4884.6 | +0.0 | 168285.9 | 17539.9 | 30536.9 | 177.2 / 46 | 0.0 | 0 | 4.24 | `STABLE` |
| Offshore wind 10 m/s (180°) | 26 | 5104.0 | +219.4 | 156514.2 | 10534.8 | 42226.2 | 259.6 / 66 | 0.0 | 0 | 3.78 | `CRITICAL_AIRLIFT` |
| Offshore wind 15 m/s (180°) | 59 | 5285.3 | +400.7 | 150464.4 | 10534.8 | 48229.2 | 306.4 / 78 | 0.0 | 0 | 3.65 | `CRITICAL_AIRLIFT` |
| Offshore wind 20 m/s (180°) | 105 | 5720.4 | +835.8 | 142031.3 | 10534.8 | 56597.0 | 371.7 / 94 | 0.0 | 0 | 3.66 | `CRITICAL_AIRLIFT` |
| Onshore wind 20 m/s (0°) | 0 | 4884.6 | +0.0 | 168285.9 | 17539.9 | 30536.9 | 177.2 / 46 | 0.0 | 0 | 3.71 | `ADAPTED` |
| Fuel shortage 30% | 0 | 4996.9 | +112.3 | 160856.3 | 13259.7 | 37897.2 | 246.0 / 63 | 0.5 | 0 | 3.81 | `HIGH_STRESS` |
| Fuel shortage 60% | 0 | 7440.8 | +2556.2 | 152584.2 | 8137.1 | 23500.8 | 4032.5 / 1009 | 18882.5 | 0 | 3.83 | `HIGH_STRESS` |
| Vessel breakdown (5 vessels) | 0 | 4958.3 | +73.7 | 163424.7 | 14778.3 | 35353.4 | 221.9 / 57 | 0.0 | 0 | 3.72 | `HIGH_STRESS` |
| Vessel breakdown (10 vessels) | 0 | 5036.6 | +152.0 | 158191.9 | 11645.1 | 40537.1 | 271.0 / 69 | 0.0 | 0 | 3.80 | `HIGH_STRESS` |
| Combined: 15 m/s + 30% fuel + 5 bd | 59 | 6011.2 | +1126.6 | 140781.4 | 6682.6 | 49301.9 | 409.6 / 104 | 8507.1 | 0 | 4.53 | `CRITICAL_AIRLIFT` |
| Combined extreme: 20 m/s + 60% fuel + 10 bd | 105 | 12021.5 | +7136.9 | 122902.2 | 3108.5 | 33160.8 | 15068.6 / 3768 | 27868.4 | 0 | 3.75 | `CRITICAL_AIRLIFT` |

### 4.3 Evenkia (`evenkia_2026`) Wind Setdown & Non-Hydrological Stress Sweep

| Scenario | Max Wind Setdown (cm) | Cost (M ₽) | Δ Cost (M ₽) | River (t) | Lighterage (t) | Winter Road (t) | Aviation (t / fl) | Unmet Cat 2 (t) | Groundings | Solve (ms) | Status Badge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (0 stress) | 0 | 455.7 | +0.0 | 12548.0 | 739.9 | 1841.3 | 110.7 / 29 | 0.0 | 0 | 3.25 | `STABLE` |
| Offshore wind 10 m/s (180°) | 0 | 455.7 | +0.0 | 12548.0 | 739.9 | 1841.3 | 110.7 / 29 | 0.0 | 0 | 3.18 | `ADAPTED` |
| Offshore wind 15 m/s (180°) | 0 | 455.7 | +0.0 | 12548.0 | 739.9 | 1841.3 | 110.7 / 29 | 0.0 | 0 | 4.66 | `ADAPTED` |
| Offshore wind 20 m/s (180°) | 0 | 455.7 | +0.0 | 12548.0 | 739.9 | 1841.3 | 110.7 / 29 | 0.0 | 0 | 5.00 | `ADAPTED` |
| Onshore wind 20 m/s (0°) | 0 | 455.7 | +0.0 | 12548.0 | 739.9 | 1841.3 | 110.7 / 29 | 0.0 | 0 | 4.74 | `ADAPTED` |
| Fuel shortage 30% | 0 | 489.8 | +34.1 | 12184.1 | 558.4 | 2056.6 | 141.0 / 36 | 118.3 | 0 | 4.78 | `CRITICAL_AIRLIFT` |
| Fuel shortage 60% | 0 | 689.1 | +233.4 | 11785.5 | 342.2 | 1320.0 | 345.3 / 88 | 1049.2 | 0 | 4.94 | `CRITICAL_AIRLIFT` |
| Vessel breakdown (5 vessels) | 0 | 491.0 | +35.3 | 12033.1 | 478.4 | 2313.1 | 153.8 / 40 | 0.0 | 0 | 3.45 | `CRITICAL_AIRLIFT` |
| Vessel breakdown (10 vessels) | 0 | 531.5 | +75.8 | 11451.5 | 150.1 | 2844.8 | 203.7 / 52 | 0.0 | 0 | 3.21 | `CRITICAL_AIRLIFT` |
| Combined: 15 m/s + 30% fuel + 5 bd | 0 | 524.5 | +68.8 | 11796.9 | 348.6 | 2310.0 | 173.9 / 45 | 219.2 | 0 | 3.27 | `CRITICAL_AIRLIFT` |
| Combined extreme: 20 m/s + 60% fuel + 10 bd | 0 | 937.5 | +481.8 | 11301.8 | 61.3 | 1320.0 | 745.0 / 189 | 1133.2 | 0 | 3.19 | `CRITICAL_AIRLIFT` |

---

## 5. HiGHS MILP Solver Performance & Live API Load Benchmark

### 5.1 200-Run Core MILP Latency, Optimality & Determinism (`scripts/run_benchmarks.py`, Suite 5 — `5.569 s`)

| Region | MILP Dims (Vars / Int / Constr) | Timed Runs | Optimal | Exact Determinism | Core min (ms) | Core p50 (ms) | Core p95 (ms) | Core p99 (ms) | Core max (ms) | Full (+4CF) p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yakutia_2026` | 45 / 15 / 32 | 100 | 100/100 | `True` | 3.241 | 3.674 | 5.200 | 5.779 | 5.860 | 39.973 / 42.396 |
| `evenkia_2026` | 30 / 10 / 21 | 100 | 100/100 | `True` | 2.961 | 3.219 | 4.106 | 4.731 | 5.479 | 35.744 / 37.135 |
| **Combined (200 runs)** | — | **200** | **200/200** | **`True`** | **2.961** | **3.587** | **4.729** | **5.656** | **5.860** | — |

### 5.2 2D Stress Grid (`depth -50..+30 cm` × `tariff -30%..+40%` = 72 cells/region) & Extreme Probes

| Region | Cells | Optimal | 0 Groundings | 0 NaNs | Monotone (Depth / Tariff) | Cost Range (M ₽) | Base `(0, 0)` (M ₽) | Solve p50 / p95 (ms) | Extreme Probes (`wd120/ew3`, `0 cm channel`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `yakutia_2026` | 72 | `True` | `True` | `True` | `True / True` | `3363.2 .. 7967.0` | `4884.6` | `3.652 / 5.586` | `OPTIMAL`, 0 gnd, 100% Cat 1, airlift warning emitted, 0t water on 0 cm channel |
| `evenkia_2026` | 72 | `True` | `True` | `True` | `True / True` | `298.2 .. 1164.3` | `455.7` | `3.159 / 3.966` | `OPTIMAL`, 0 gnd, 100% Cat 1, airlift warning emitted, 0t water on 0 cm channel |

### 5.3 Sensitivity Grid & Asymmetric Forecast Bias (`scripts/benchmark_solver.py` — 40 solves in `4.68 s`)

- **Yakutia (`yakutia_2026`):** `first_alert = 2026-09-02` (`lead_days = 27`), `p50 = 5.55 ms`, `p95 = 6.39 ms`, 0 groundings, 100% Cat 1, `<= 0.1 t` mass error across all 20 cells (`wd=0..60 cm`, `ew=7..28 d`: cost `4656.0M` at `wd=0/ew=28d` to `6122.3M` at `wd=60/ew=7d`).
- **Evenkia (`evenkia_2026`):** `first_alert = 2026-06-14` (`lead_days = 13`), `p50 = 5.25 ms`, `p95 = 5.66 ms`, 0 groundings, 100% Cat 1, `<= 0.1 t` mass error across all 20 cells (`410.4M` at `wd=0/ew=28d` to `945.6M` at `wd=60/ew=7d`).

| Forecast Depth Bias (cm) | Yakutia Cost (M ₽) | Yakutia Δ (M ₽) | Yakutia Flights | Yakutia Groundings | Evenkia Cost (M ₽) | Evenkia Δ (M ₽) | Evenkia Flights | Evenkia Groundings |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| −45 (conservative FP) | 5528.2 | +643.6 | 96 | **0** | 811.9 | +356.2 | 124 | **0** |
| −30 (conservative FP) | 5377.3 | +492.7 | 86 | **0** | 672.9 | +217.2 | 86 | **0** |
| −15 (conservative FP) | 5157.6 | +273.0 | 77 | **0** | 503.0 | +47.3 | 40 | **0** |
| **0 (unbiased MILP)** | **4884.6** | **+0.0** | **46** | **0** | **455.7** | **+0.0** | **29** | **0** |
| +15 (optimistic FN) | 5174.1 | +289.5 | 125 | **1** | 515.7 | +60.0 | 48 | **2** |
| +30 (optimistic FN) | 5217.8 | +333.2 | 161 | **1** | 535.0 | +79.3 | 55 | **2** |

### 5.4 Unseen 3rd Region (`kolyma_2026`) & Multi-Node MILP Scalability

- **Unseen `kolyma_2026` (2 nodes, 30 timed runs):** `status = OPTIMAL`, `groundings = 0`, `Cat 1 = 100.0%`, `cost = 1556.2M ₽` (`+199.6M ₽` baseline saving, `+261.8M ₽` optimistic saving, `5900.0 t` lighterage, `23` aviation flights, `4` counterfactual levers), `p50 = 3.272 ms`, `p95 = 4.511 ms`.

| Nodes | MILP Variables | Integer Vars | Constraints | Status | Groundings | Cat 1 | p50 (ms) | p95 (ms) | max (ms) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 2 | 30 | 10 | 22 | `OPTIMAL` | 0 | 100.0% | 3.357 | 5.248 | 5.411 |
| 10 | 150 | 50 | 102 | `OPTIMAL` | 0 | 100.0% | 6.597 | 8.007 | 8.289 |
| 25 | 375 | 125 | 252 | `OPTIMAL` | 0 | 100.0% | 12.412 | 15.317 | 15.582 |
| 50 | 750 | 250 | 502 | `OPTIMAL` | 0 | 100.0% | 30.459 | 36.260 | 36.695 |

### 5.5 Live 18-Endpoint Concurrent API Load Benchmark (`uvicorn backend.main:app`)

- **Configuration:** ephemeral local port `127.0.0.1:62011`, `concurrency = 8` workers, `15` rounds × `18` endpoints = **`270` requests**
- **Reliability:** `0` errors, `0` HTTP 5xx (`100.0%` HTTP 200)
- **Aggregate Throughput & Latency:** `38.12 req/s` (`wall = 7.083 s`) | `min = 8.337 ms` | `p50 = 34.192 ms` | `mean = 103.329 ms` | `p95 = 396.831 ms` | `p99 = 1427.970 ms` | `max = 1523.733 ms`

| Endpoint | Req | Err | 5xx | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GET /api/health` | 15 | 0 | 0 | 31.08 | 111.05 | 152.82 | 163.26 |
| `GET /api/regions` | 15 | 0 | 0 | 20.36 | 99.82 | 120.99 | 126.28 |
| `GET /api/regions/yakutia/geo` | 15 | 0 | 0 | 30.91 | 152.00 | 165.24 | 168.55 |
| `GET /api/regions/evenkia/geo` | 15 | 0 | 0 | 31.32 | 125.98 | 174.75 | 186.94 |
| `GET /api/regions/yakutia/forecast` | 15 | 0 | 0 | 40.13 | 101.70 | 104.59 | 105.31 |
| `GET /api/regions/evenkia/forecast` | 15 | 0 | 0 | 22.73 | 90.97 | 176.49 | 197.87 |
| `POST /api/regions/yakutia/reroute` | 15 | 0 | 0 | 26.59 | 334.03 | 797.10 | 912.86 |
| `POST /api/regions/evenkia/reroute` | 15 | 0 | 0 | 23.50 | 195.22 | 430.12 | 488.84 |
| `POST /api/regions/yakutia/counterfactuals` | 15 | 0 | 0 | 27.30 | 285.01 | 714.75 | 822.19 |
| `GET /api/regions/yakutia/compare-2026` | 15 | 0 | 0 | 31.29 | 1490.14 | 1517.01 | 1523.73 |
| `GET /api/regions/evenkia/compare-2026` | 15 | 0 | 0 | 55.77 | 1427.52 | 1452.71 | 1459.01 |
| `GET /api/regions/yakutia/sensitivity` | 15 | 0 | 0 | 23.42 | 113.85 | 194.31 | 214.42 |
| `GET /api/sentinel/evenkia_2026` | 15 | 0 | 0 | 53.39 | 98.94 | 159.10 | 174.15 |
| `GET /api/sentinel/evenkia_2026/image` | 15 | 0 | 0 | 180.83 | 403.68 | 553.93 | 591.49 |
| `GET /api/regions/yakutia/export-contract` | 15 | 0 | 0 | 37.80 | 82.65 | 95.10 | 98.21 |
| `GET /api/regions/evenkia/export-csv` | 15 | 0 | 0 | 20.25 | 258.74 | 591.08 | 674.16 |
| `POST /api/validate-contract` | 15 | 0 | 0 | 38.13 | 56.74 | 57.69 | 57.93 |
| `POST /api/simulate-region (kolyma)` | 15 | 0 | 0 | 124.10 | 380.03 | 417.67 | 427.08 |

---

## 6. Test Suite & Guard Verification Summary

| Verification Command / Test Module | Scope | Result |
|---|---|---|
| `tests/test_invariants.py` | Physical draft, mass conservation, 411-FZ invariants | **11 passed** |
| `tests/test_invariants_property.py` | Seeded property invariants, monotonicity & pitch parity guard | **8 passed** |
| `tests/test_hitl_latch_pareto.py` | HITL latch, Pareto frontier & `precompute.py --check` bit-for-bit parity | **7 passed** |
| `tests/test_ice_and_gpr.py` | Probabilistic ice closure zero-leakage/monotonicity & GPR RBF+WhiteKernel | **9 passed** |
| `tests/test_dzz_assimilation.py` | Real Sentinel-1 SAR / Sentinel-2 MNDWI provenance, causality, gating & ablation | **23 passed** |
| `tests/test_wind_and_nonhydro_stress.py` | Estuarine wind setdown physics + fuel/vessel breakdown MILP property sweeps | **11 passed** |
| **Combined 6-file `pytest` Gate** | `pytest -q tests/test_invariants.py ... tests/test_wind_and_nonhydro_stress.py` | **69 passed in 39.87s (exit 0)** |
| `python scripts/verify_pitch_numbers.py --strict` | Live docs & artifact numeric parity (README, ECONOMICS, DZZ_EVIDENCE) | **234/234 passed (exit 0)** |
| `python scripts/benchmark_solver.py` | 40-cell 2D sensitivity sweep + 6-point forecast bias asymmetry | **40/40 solves passed in 4.68s (exit 0)** |
| `python scripts/run_benchmarks.py` | Full 6-suite ML + GPR + Ice + DZZ + Wind/Non-Hydro + MILP + API benchmark | **100% passed in 114.626s (exit 0)** |
