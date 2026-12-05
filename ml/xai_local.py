"""Standalone local per-node XAI risk decomposition (0-100) and model applicability module.

Provides fast, deterministic, CPU-only (< 3 ms per node, target < 0.5 ms) additive factor
decomposition of river shallowing / navigation disruption risk on a 0-100 scale, paired with:
- Real cached SHA-256 verification metadata for ``ml/artifacts/hydro_forecast_bundle.joblib``
  (invalidated automatically by resolved path, mtime_ns, and byte size).
- A structured 4-item Applicability Boundary block ("What this calculation does NOT prove" /
  "Что расчёт НЕ доказывает") enforcing read-only Shadow Mode transparency.

Design guarantees:
- 100% region-agnostic (zero hardcoded region names or region lookup tables).
- Pure stdlib + numpy (zero heavy ML dependencies at import time; optional lazy ``joblib``
  only when explicitly requesting bundle inspection).
- Monotonicity: increasing any adverse hydro-meteorological driver monotonically increases
  (never decreases) that factor's contribution and the total ``risk_score_0_100``.
- Exact additive sum consistency: factor contributions sum to ``risk_score_0_100`` within
  <= 1e-6 (and display integer points reconcile exactly to ``risk_score_int`` via largest
  remainder while keeping zero factors strictly at 0).
- Strict determinism: bit-identical outputs regardless of input dict key insertion order.
- Zero NaN / Inf: all non-finite or missing inputs are sanitized safely so outputs are always
  strict RFC-8259 finite JSON.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ml.features import V3_FEATURE_NAMES as FEATURE_NAMES

SCHEMA_VERSION = "1.0.0"
METHOD_ID = "additive_monotonic_hydrometeo_xai_0_100"

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_PATH = ROOT_DIR / "ml" / "artifacts" / "forecast_bundle_v3.joblib"

# Numerical safety ceiling for extreme / +Inf adverse signals before saturation.
MAX_FINITE_SIGNAL = 1e9
MAX_EXPONENT_ARG = 700.0
SUM_CONSISTENCY_TOL = 1e-6
POINT_DECIMALS = 4

# Universal open-water physical reference baselines (basin-agnostic Arctic summer priors).
PRECIP_7D_REF_MM = 10.0
PRECIP_14D_REF_MM = 22.0
PRECIP_30D_REF_MM = 45.0
TEMP_SUMMER_BASELINE_C = 10.5
OPEN_WATER_START_DOY = 152  # Jun 1 (non-leap)
OPEN_WATER_SPAN_DAYS = 121.0  # Jun 1 .. Sep 30


@dataclass(frozen=True)
class FactorSpec:
    """Immutable specification of one additive hydro-meteorological risk factor."""

    id: str
    max_points: float
    tau: float
    unit: str
    label_ru: str
    short_label_ru: str
    label_en: str


# Canonical ordered factor specifications (weights sum strictly to 100.0).
FACTOR_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec(
        id="glofas_discharge_drop",
        max_points=40.0,
        tau=0.50,
        unit="drop_index",
        label_ru="Спад стока GloFAS (отрицательная аномалия)",
        short_label_ru="спад стока GloFAS",
        label_en="GloFAS river discharge drop / negative anomaly",
    ),
    FactorSpec(
        id="era5_precip_deficit",
        max_points=25.0,
        tau=0.50,
        unit="deficit_ratio",
        label_ru="Дефицит осадков ERA5",
        short_label_ru="дефицит осадков ERA5",
        label_en="ERA5 precipitation deficit",
    ),
    FactorSpec(
        id="temperature_anomaly",
        max_points=15.0,
        tau=3.00,
        unit="deg_c_above_norm",
        label_ru="Температурная аномалия ERA5 (испарение и протаивание)",
        short_label_ru="температурная аномалия ERA5",
        label_en="ERA5 temperature anomaly (evaporation & permafrost thaw)",
    ),
    FactorSpec(
        id="seasonal_shallowing",
        max_points=20.0,
        tau=0.50,
        unit="recession_index",
        label_ru="Сезонное обмеление (спад гидрографа)",
        short_label_ru="сезонное обмеление",
        label_en="Seasonal hydrograph recession / late-navigation shallowing",
    ),
)

FACTOR_ORDER: tuple[str, ...] = tuple(spec.id for spec in FACTOR_SPECS)
FACTOR_SPEC_BY_ID: dict[str, FactorSpec] = {spec.id: spec for spec in FACTOR_SPECS}

__all__ = [
    "DEFAULT_BUNDLE_PATH",
    "FACTOR_ORDER",
    "FACTOR_SPECS",
    "FACTOR_SPEC_BY_ID",
    "FactorSpec",
    "METHOD_ID",
    "SCHEMA_VERSION",
    "build_applicability_boundary_block",
    "decompose_node_risk",
    "explain_node_risk",
    "explain_region_forecast",
    "extract_drivers_from_features",
    "extract_drivers_from_forecast_row",
    "get_applicability_boundary",
    "get_model_bundle_metadata",
    "inspect_bundle_metadata",
]

# Exactly 4 structured domain-accurate applicability boundary items (region-agnostic).
_APPLICABILITY_BOUNDARY_ITEMS: tuple[dict[str, str], ...] = (
    {
        "id": "not_official_hydromet_or_bathymetry",
        "title_ru": "Не заменяет гидропосты Росгидромета и промеры глубин",
        "statement_ru": (
            "Расчёт опирается на прокси-кривую расхода H(Q) и открытый реанализ стока/погоды "
            "(GloFAS v4, ERA5) и НЕ заменяет официальные наблюдения гидропостов Росгидромета, "
            "русловые промеры глубин и действующие судоходные лоции."
        ),
        "statement_en": (
            "This score relies on proxy discharge-to-depth curves and open reanalysis "
            "(GloFAS v4, ERA5) and does NOT replace official Roshydromet hydrometric gauges, "
            "river bathymetric sounding surveys, or official navigational charts."
        ),
        "mitigation_ru": (
            "Перед выпуском судна и назначением проходной осадки сверять глубины лимитирующих "
            "перекатов по оперативным сводкам бассейновой администрации и промерам русловых партий."
        ),
    },
    {
        "id": "no_hyperlocal_channel_hazard_guarantee",
        "title_ru": "Не доказывает отсутствие локальных русловых опасностей",
        "statement_ru": (
            "Низкий расчётный балл риска НЕ доказывает отсутствие гиперлокальных опасностей "
            "ниже пространственного разрешения бассейнового реанализа: ледовых заторов, "
            "быстрого занесения баров, сгонно-нагонных явлений и локальных штормовых нагонов."
        ),
        "statement_en": (
            "A low risk score does NOT prove the absence of hyper-local channel hazards below "
            "basin reanalysis resolution, including ice jams, rapid bar siltation, wind setup, "
            "or localized storm surge."
        ),
        "mitigation_ru": (
            "Дополнять оценку штормовыми предупреждениями, всепогодным радиолокационным "
            "мониторингом ДЗЗ (SAR) и оперативными донесениями капитанов на подходе к перекатам."
        ),
    },
    {
        "id": "no_autonomous_fgis_writeback_or_dispatch",
        "title_ru": "Не уполномочивает автономную запись во ФГИС и приказы",
        "statement_ru": (
            "Выводы модуля носят строго рекомендательный характер в режиме теневого советника "
            "(Shadow Mode, fgis_write_back=False) и НЕ дают права на автономную запись во ФГИС "
            "или выпуск обязательных диспетчерских распоряжений."
        ),
        "statement_en": (
            "Outputs are strictly advisory in read-only Shadow Mode (fgis_write_back=False) and "
            "do NOT authorize autonomous write-back into FGIS or binding operational dispatch orders."
        ),
        "mitigation_ru": (
            "Все решения по перемаршрутизации, лихтеровке и корректировке плана завоза принимает "
            "и утверждает ответственный диспетчер в контуре контроля человеком (HITL)."
        ),
    },
    {
        "id": "no_out_of_distribution_or_anthropogenic_guarantee",
        "title_ru": "Не гарантирует точность вне распределения 2015–2026 и при гидротехнике",
        "statement_ru": (
            "Оценка НЕ гарантирует точность за пределами гидрометеорологического обучающего "
            "распределения 2015–2026 гг. и при немоделируемых антропогенных вмешательствах "
            "(нештатные сбросы водохранилищ, дноуглубительные работы, перекрытие проток)."
        ),
        "statement_en": (
            "Accuracy is NOT guaranteed outside the 2015-2026 hydro-climatic training distribution "
            "or under unmodeled anthropogenic interventions such as reservoir releases or dredging."
        ),
        "mitigation_ru": (
            "При выходе режима стока за исторический диапазон 2015–2026 гг. или изменении "
            "гидротехнического регулирования переходить на ручной контроль и перекалибровку модели."
        ),
    },
)


def get_applicability_boundary() -> list[dict[str, str]]:
    """Return a fresh copy of the 4-item applicability boundary ('what this does NOT prove')."""
    return [dict(item) for item in _APPLICABILITY_BOUNDARY_ITEMS]


def build_applicability_boundary_block() -> dict[str, Any]:
    """Build the complete applicability boundary payload with legal/shadow-mode flags."""
    return {
        "title_ru": "Что расчёт НЕ доказывает (границы применимости)",
        "title_en": "What this calculation does NOT prove (applicability boundary)",
        "advisory_mode": "SHADOW_MODE_READ_ONLY",
        "fgis_write_back": False,
        "pdn_152fz_processed": False,
        "items": get_applicability_boundary(),
    }


@lru_cache(maxsize=32)
def _sha256_file_cached(resolved_path: str, mtime_ns: int, size_bytes: int) -> str:
    """Hash a file in 64 KB chunks; cached strictly by (path, mtime_ns, size_bytes)."""
    # mtime_ns and size_bytes participate in the cache key so any file update invalidates cache.
    _ = (mtime_ns, size_bytes)
    hasher = hashlib.sha256()
    with open(resolved_path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def get_model_bundle_metadata(
    bundle_path: str | Path | None = None,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute and cache real SHA-256 metadata for the trained ML bundle artifact.

    Cache invalidates automatically whenever path, mtime_ns, or byte size changes.
    Missing or unreadable custom paths are handled gracefully (verified=False, never crashes).
    """
    if bundle_path is None:
        path = DEFAULT_BUNDLE_PATH
    else:
        path = Path(bundle_path).resolve()

    resolved_str = str(path)
    try:
        st = os.stat(resolved_str)
    except OSError:
        return {
            "artifact_filename": path.name,
            "artifact_path": path.as_posix(),
            "exists": False,
            "sha256": None,
            "sha256_short": None,
            "bytes_size": 0,
            "verified": False,
            "verification_status": "missing_artifact",
        }

    size_bytes = int(st.st_size)
    if size_bytes <= 0:
        return {
            "artifact_filename": path.name,
            "artifact_path": path.as_posix(),
            "exists": True,
            "sha256": None,
            "sha256_short": None,
            "bytes_size": size_bytes,
            "verified": False,
            "verification_status": "empty_artifact",
        }

    try:
        digest = _sha256_file_cached(resolved_str, int(st.st_mtime_ns), size_bytes)
    except OSError:
        return {
            "artifact_filename": path.name,
            "artifact_path": path.as_posix(),
            "exists": False,
            "sha256": None,
            "sha256_short": None,
            "bytes_size": 0,
            "verified": False,
            "verification_status": "unreadable_artifact",
        }

    if expected_sha256 is not None:
        exp_clean = str(expected_sha256).strip().lower()
        verified = bool(exp_clean) and (digest == exp_clean)
        status = "matched_expected" if verified else "sha256_mismatch"
    else:
        verified = True
        status = "hashed_ok"

    return {
        "artifact_filename": path.name,
        "artifact_path": path.as_posix(),
        "exists": True,
        "sha256": digest,
        "sha256_short": digest[:16],
        "bytes_size": size_bytes,
        "verified": verified,
        "verification_status": status,
    }


def inspect_bundle_metadata(
    bundle_path: str | Path | None = None,
    *,
    bundle: Mapping[str, Any] | None = None,
    load_bundle: bool = False,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Return SHA-256 artifact metadata plus optional model-bundle summary (lazy joblib)."""
    meta = get_model_bundle_metadata(bundle_path, expected_sha256=expected_sha256)
    loaded = bundle

    if loaded is None and load_bundle and meta["exists"]:
        import joblib  # Lazy optional import: keeps module import zero-heavy-dep.

        target = DEFAULT_BUNDLE_PATH if bundle_path is None else Path(bundle_path).resolve()
        try:
            loaded = joblib.load(target)
        except Exception:
            loaded = None

    if isinstance(loaded, Mapping):
        feature_names = loaded.get("feature_names")
        meta["bundle_summary"] = {
            "schema_version": loaded.get("schema_version"),
            "trained_at_utc": loaded.get("trained_at_utc"),
            "train_years": loaded.get("train_years"),
            "horizon_days": loaded.get("horizon_days"),
            "selected_reg_name": loaded.get("selected_reg_name"),
            "selected_cls_name": loaded.get("selected_cls_name"),
            "feature_count": len(feature_names) if isinstance(feature_names, Sequence) else None,
        }
    return meta


def _sanitize_signed(value: Any, *, cap: float = MAX_FINITE_SIGNAL) -> tuple[float | None, bool]:
    """Convert any scalar into a bounded finite float or None; returns (val, was_sanitized)."""
    if value is None or isinstance(value, bool):
        return None, True
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None, True

    if math.isnan(num):
        return None, True
    if math.isinf(num):
        return (cap if num > 0.0 else -cap), True
    if num > cap:
        return cap, False
    if num < -cap:
        return -cap, False
    return num, False


def _sanitize_adverse_driver(value: Any) -> tuple[float, bool]:
    """Sanitize a direct adverse driver scalar to a finite float in [0.0, MAX_FINITE_SIGNAL]."""
    num, was_sanitized = _sanitize_signed(value, cap=MAX_FINITE_SIGNAL)
    if num is None:
        return 0.0, True
    if num <= 0.0:
        return 0.0, was_sanitized
    return num, was_sanitized


def _saturating_response(adverse_value: float, tau: float) -> float:
    """Strictly monotonic concave saturation mapping [0, +inf) -> [0.0, 1.0].

    Uses ``-math.expm1(-min(x / tau, 700.0))`` for full accuracy near zero, strict
    monotonicity across the entire operational domain, and zero overflow at extreme inputs.
    """
    if adverse_value <= 0.0 or tau <= 0.0:
        return 0.0
    arg = adverse_value / tau
    if arg >= MAX_EXPONENT_ARG:
        return 1.0
    val = -math.expm1(-arg)
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def _risk_band(score_0_100: float) -> tuple[str, str]:
    if score_0_100 >= 75.0:
        return "CRITICAL", "Критический риск"
    if score_0_100 >= 50.0:
        return "HIGH", "Высокий риск"
    if score_0_100 >= 25.0:
        return "MEDIUM", "Повышенный риск"
    return "LOW", "Низкий риск"


def _reconcile_display_ints(points: Sequence[float], max_points: Sequence[float], total_int: int) -> list[int]:
    """Reconcile integer display points to ``total_int`` via deterministic Largest Remainder.

    Guarantees:
    - ``sum(result) == total_int`` exactly.
    - ``0 <= result[i] <= int(round(max_points[i]))`` for every factor.
    - Factors with strictly ``points[i] <= 0.0`` always receive ``0`` integer points.
    - Ties broken deterministically by canonical factor index.
    """
    n = len(points)
    caps = [int(round(m)) for m in max_points]
    floors = [min(caps[i], max(0, int(math.floor(points[i])))) for i in range(n)]
    target = max(0, min(sum(caps), int(total_int)))
    diff = target - sum(floors)

    if diff > 0:
        remainders = [
            (points[i] - floors[i], -i, i)
            for i in range(n)
            if points[i] > 0.0 and floors[i] < caps[i]
        ]
        remainders.sort(reverse=True)
        for _, _, idx in remainders[:diff]:
            floors[idx] += 1
    elif diff < 0:
        # Defensive branch (not expected when total_int == round(sum(points))).
        order = sorted(
            ((points[i] - floors[i], i) for i in range(n) if floors[i] > 0),
        )
        for _, idx in order[: (-diff)]:
            floors[idx] -= 1

    return floors


def _weighted_adverse_blend(
    terms: Sequence[tuple[str, float, float]],
    present_map: Mapping[str, float],
) -> tuple[float, bool]:
    """Compute a deterministic weighted average over present finite terms in canonical order."""
    num = 0.0
    den = 0.0
    used_any = False
    for key, weight, val in terms:
        if key in present_map:
            num += weight * val
            den += weight
            used_any = True
    if not used_any or den <= 0.0:
        return 0.0, False
    return max(0.0, num / den), True


def _doy_to_seasonal_shallowing(doy: int) -> float:
    """Map calendar day-of-year monotonically across Jun-Sep navigation recession to [0, 1]."""
    if doy <= OPEN_WATER_START_DOY:
        return 0.0
    return min(1.0, (float(doy) - float(OPEN_WATER_START_DOY)) / OPEN_WATER_SPAN_DAYS)


def _parse_as_of_doy(as_of_date: Any, sanitized_fields: list[str]) -> int | None:
    if as_of_date is None:
        return None
    if isinstance(as_of_date, date):
        return int(as_of_date.timetuple().tm_yday)
    try:
        dt = date.fromisoformat(str(as_of_date).strip()[:10])
        return int(dt.timetuple().tm_yday)
    except ValueError:
        sanitized_fields.append("as_of_date")
        return None


def _coerce_feature_mapping(
    feature_row: Mapping[str, Any] | Sequence[float] | np.ndarray,
    feature_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Normalize a feature dict or ordered vector into a name->value mapping."""
    if isinstance(feature_row, Mapping):
        return dict(feature_row)

    names = tuple(feature_names) if feature_names is not None else tuple(FEATURE_NAMES)
    arr = np.asarray(feature_row, dtype=object).reshape(-1)
    n = min(len(names), int(arr.size))
    return {names[i]: arr[i] for i in range(n)}


def extract_drivers_from_features(
    feature_row: Mapping[str, Any] | Sequence[float] | np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Map raw ``ml/features.py`` causal features (or direct keys) into the 4 adverse drivers.

    Returns ``(drivers_dict, sanitized_fields)`` where every driver value is finite >= 0.0
    and monotonically non-decreasing with hydrological/meteorological stress.
    """
    raw = _coerce_feature_mapping(feature_row, feature_names=feature_names)
    sanitized_fields: list[str] = []

    # Sanitize all recognized keys in fixed canonical order for strict determinism.
    recognized_keys: tuple[str, ...] = (
        *FACTOR_ORDER,
        "log_q_rel_0",
        "z_q_doy",
        "log_q_margin_to_crit",
        "log_q_delta_14d",
        "log_q_delta_7d",
        "days_below_p30_14d",
        "precip_sum_7d",
        "precip_sum_14d",
        "precip_sum_30d",
        "temp_mean_7d",
        "temp_mean_14d",
        "temp_delta_7d",
        "pdd_cum_k",
        "doy_disruption_prior",
        "doy_fut14_med_rel",
        "fdd_cum_h",
        "day_of_year",
        "doy",
    )

    clean: dict[str, float] = {}
    for key in recognized_keys:
        if key not in raw:
            continue
        val, bad = _sanitize_signed(raw[key], cap=MAX_FINITE_SIGNAL)
        if bad:
            sanitized_fields.append(key)
        if val is not None:
            clean[key] = val

    # 1. glofas_discharge_drop
    if "glofas_discharge_drop" in raw:
        glofas_val = max(0.0, clean.get("glofas_discharge_drop", 0.0))
    else:
        q_terms: list[tuple[str, float, float]] = [
            ("log_q_rel_0", 0.30, max(0.0, -clean.get("log_q_rel_0", 0.0)) / 1.5),
            ("z_q_doy", 0.25, max(0.0, -clean.get("z_q_doy", 0.0)) / 2.5),
            ("log_q_margin_to_crit", 0.20, max(0.0, -clean.get("log_q_margin_to_crit", 0.0)) / 1.2),
            ("log_q_delta_14d", 0.15, max(0.0, -clean.get("log_q_delta_14d", 0.0)) / 1.8),
            ("days_below_p30_14d", 0.10, max(0.0, min(1.0, clean.get("days_below_p30_14d", 0.0)))),
        ]
        if "log_q_delta_14d" not in clean and "log_q_delta_7d" in clean:
            q_terms.append(("log_q_delta_7d", 0.15, max(0.0, -clean["log_q_delta_7d"]) / 1.2))
        glofas_val, _ = _weighted_adverse_blend(q_terms, clean)

    # 2. era5_precip_deficit
    if "era5_precip_deficit" in raw:
        precip_val = max(0.0, clean.get("era5_precip_deficit", 0.0))
    else:
        p_terms: list[tuple[str, float, float]] = [
            (
                "precip_sum_14d",
                0.45,
                max(0.0, (PRECIP_14D_REF_MM - max(0.0, clean.get("precip_sum_14d", PRECIP_14D_REF_MM))) / PRECIP_14D_REF_MM),
            ),
            (
                "precip_sum_30d",
                0.35,
                max(0.0, (PRECIP_30D_REF_MM - max(0.0, clean.get("precip_sum_30d", PRECIP_30D_REF_MM))) / PRECIP_30D_REF_MM),
            ),
            (
                "precip_sum_7d",
                0.20,
                max(0.0, (PRECIP_7D_REF_MM - max(0.0, clean.get("precip_sum_7d", PRECIP_7D_REF_MM))) / PRECIP_7D_REF_MM),
            ),
        ]
        precip_val, _ = _weighted_adverse_blend(p_terms, clean)

    # 3. temperature_anomaly (deg C above summer baseline)
    if "temperature_anomaly" in raw:
        temp_val = max(0.0, clean.get("temperature_anomaly", 0.0))
    else:
        t_terms: list[tuple[str, float, float]] = [
            ("temp_mean_7d", 0.40, max(0.0, clean.get("temp_mean_7d", TEMP_SUMMER_BASELINE_C) - TEMP_SUMMER_BASELINE_C)),
            ("temp_mean_14d", 0.30, max(0.0, clean.get("temp_mean_14d", TEMP_SUMMER_BASELINE_C) - TEMP_SUMMER_BASELINE_C)),
            ("temp_delta_7d", 0.20, max(0.0, clean.get("temp_delta_7d", 0.0))),
            ("pdd_cum_k", 0.10, max(0.0, (clean.get("pdd_cum_k", 0.80) - 0.80) * 6.0)),
        ]
        temp_val, _ = _weighted_adverse_blend(t_terms, clean)

    # 4. seasonal_shallowing
    if "seasonal_shallowing" in raw:
        seas_val = max(0.0, clean.get("seasonal_shallowing", 0.0))
    else:
        s_terms: list[tuple[str, float, float]] = [
            ("doy_disruption_prior", 0.55, max(0.0, min(1.0, clean.get("doy_disruption_prior", 0.0)))),
            ("doy_fut14_med_rel", 0.35, max(0.0, -clean.get("doy_fut14_med_rel", 0.0)) / 1.5),
            ("fdd_cum_h", 0.10, max(0.0, clean.get("fdd_cum_h", 0.0)) / 0.15),
        ]
        seas_val, used_s = _weighted_adverse_blend(s_terms, clean)
        if not used_s:
            doy_raw = clean.get("day_of_year", clean.get("doy"))
            if doy_raw is not None:
                seas_val = _doy_to_seasonal_shallowing(int(round(max(1.0, min(366.0, doy_raw)))))

    drivers = {
        "glofas_discharge_drop": min(MAX_FINITE_SIGNAL, max(0.0, glofas_val)),
        "era5_precip_deficit": min(MAX_FINITE_SIGNAL, max(0.0, precip_val)),
        "temperature_anomaly": min(MAX_FINITE_SIGNAL, max(0.0, temp_val)),
        "seasonal_shallowing": min(MAX_FINITE_SIGNAL, max(0.0, seas_val)),
    }
    return drivers, sorted(set(sanitized_fields))


def extract_drivers_from_forecast_row(
    forecast_row: Mapping[str, Any],
    *,
    water_drop_cm: Any = 0.0,
    feature_row: Mapping[str, Any] | Sequence[float] | np.ndarray | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Extract the 4 adverse drivers from a ``ml/forecast_model.py`` node forecast dict.

    When ``feature_row`` is also supplied, hydro-meteorological drivers are extracted directly
    from the causal features and augmented monotonically with any extra ``water_drop_cm`` stress.
    When only ``forecast_row`` is provided, discharge drop and seasonal shallowing are computed
    from observed forecast fields without fabricating unobserved ERA5 anomalies.
    """
    sanitized_fields: list[str] = []

    wd_num, wd_bad = _sanitize_signed(water_drop_cm, cap=MAX_FINITE_SIGNAL)
    if wd_bad:
        sanitized_fields.append("water_drop_cm")
    wd = max(0.0, wd_num if wd_num is not None else 0.0)

    nrm_num, nrm_bad = _sanitize_signed(forecast_row.get("normal_depth_cm"), cap=MAX_FINITE_SIGNAL)
    if nrm_bad and "normal_depth_cm" in forecast_row:
        sanitized_fields.append("normal_depth_cm")
    normal_depth = nrm_num if (nrm_num is not None and nrm_num > 0.0) else 200.0

    if feature_row is not None:
        drivers, feat_san = extract_drivers_from_features(feature_row)
        sanitized_fields.extend(feat_san)
        if wd > 0.0:
            drivers["glofas_discharge_drop"] = min(
                MAX_FINITE_SIGNAL,
                drivers["glofas_discharge_drop"] + (wd / max(100.0, normal_depth)),
            )
        return drivers, sorted(set(sanitized_fields))

    # Direct extraction from forecast node payload (+ any nested direct keys).
    fc_depth_num, fc_bad = _sanitize_signed(forecast_row.get("forecast_min_depth_cm"), cap=MAX_FINITE_SIGNAL)
    if fc_bad and "forecast_min_depth_cm" in forecast_row:
        sanitized_fields.append("forecast_min_depth_cm")

    eff_depth = (fc_depth_num - wd) if fc_depth_num is not None else None
    depth_drop_ratio = 0.0
    if eff_depth is not None:
        depth_drop_ratio = max(0.0, (normal_depth - eff_depth) / normal_depth)

    # Include CUSUM early-drop statistic if sensor_health is present (strictly monotonic).
    cusum_term = 0.0
    sensor_health = forecast_row.get("sensor_health")
    if isinstance(sensor_health, Mapping):
        cd_num, cd_bad = _sanitize_signed(sensor_health.get("cusum_drop_stat"), cap=MAX_FINITE_SIGNAL)
        if cd_bad and "cusum_drop_stat" in sensor_health:
            sanitized_fields.append("sensor_health.cusum_drop_stat")
        if cd_num is not None and cd_num > 0.0:
            cusum_term = min(1.5, cd_num / 1.5)

    # Convert depth drop (H ~ Q^0.40 -> rel depth drop amplifies into discharge drop) + CUSUM.
    if "glofas_discharge_drop" in forecast_row:
        glofas_val, g_bad = _sanitize_adverse_driver(forecast_row.get("glofas_discharge_drop"))
        if g_bad:
            sanitized_fields.append("glofas_discharge_drop")
        if wd > 0.0:
            glofas_val = min(MAX_FINITE_SIGNAL, glofas_val + wd / max(100.0, normal_depth))
    else:
        glofas_val = min(MAX_FINITE_SIGNAL, 1.35 * depth_drop_ratio + 0.35 * cusum_term)

    # ERA5 precipitation & temperature: only populated if present in forecast_row (never fabricated).
    if "era5_precip_deficit" in forecast_row:
        precip_val, p_bad = _sanitize_adverse_driver(forecast_row.get("era5_precip_deficit"))
        if p_bad:
            sanitized_fields.append("era5_precip_deficit")
    else:
        precip_val = 0.0

    if "temperature_anomaly" in forecast_row:
        temp_val, t_bad = _sanitize_adverse_driver(forecast_row.get("temperature_anomaly"))
        if t_bad:
            sanitized_fields.append("temperature_anomaly")
    else:
        temp_val = 0.0

    # Seasonal shallowing from explicit value, as_of_date DOY, and/or navigable window compression.
    if "seasonal_shallowing" in forecast_row:
        seas_val, s_bad = _sanitize_adverse_driver(forecast_row.get("seasonal_shallowing"))
        if s_bad:
            sanitized_fields.append("seasonal_shallowing")
    else:
        doy = _parse_as_of_doy(forecast_row.get("as_of_date"), sanitized_fields)
        doy_score = _doy_to_seasonal_shallowing(doy) if doy is not None else None
        nav_num, nav_bad = _sanitize_signed(forecast_row.get("navigable_window_days"), cap=MAX_FINITE_SIGNAL)
        if nav_bad and "navigable_window_days" in forecast_row:
            sanitized_fields.append("navigable_window_days")
        nav_score = (
            max(0.0, min(1.0, (100.0 - max(0.0, nav_num)) / 100.0))
            if nav_num is not None
            else None
        )
        if doy_score is not None and nav_score is not None:
            seas_val = 0.65 * doy_score + 0.35 * nav_score
        elif doy_score is not None:
            seas_val = doy_score
        elif nav_score is not None:
            seas_val = nav_score
        else:
            seas_val = 0.0

    drivers = {
        "glofas_discharge_drop": min(MAX_FINITE_SIGNAL, max(0.0, glofas_val)),
        "era5_precip_deficit": min(MAX_FINITE_SIGNAL, max(0.0, precip_val)),
        "temperature_anomaly": min(MAX_FINITE_SIGNAL, max(0.0, temp_val)),
        "seasonal_shallowing": min(MAX_FINITE_SIGNAL, max(0.0, seas_val)),
    }
    return drivers, sorted(set(sanitized_fields))


def _format_summary_ru(
    total_int: int,
    factor_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Format concise HealthCraft-style Russian explanation string."""
    ranked = sorted(
        factor_rows,
        key=lambda row: (-float(row["points"]), FACTOR_ORDER.index(str(row["id"]))),
    )
    active = [row for row in ranked if float(row["points"]) > 0.0]
    if not active:
        return "Риск обмеления 0/100: значимых негативных гидрометеорологических факторов не выявлено."

    parts = [
        f"{FACTOR_SPEC_BY_ID[str(row['id'])].short_label_ru} +{int(row['display_points_int'])}"
        for row in active
    ]
    return f"Риск обмеления {total_int}/100: " + ", ".join(parts) + "."


def _compute_bundle_linear_reference(
    bundle: Mapping[str, Any],
    feature_row: Mapping[str, Any] | Sequence[float] | np.ndarray,
) -> dict[str, Any] | None:
    """Optional pure-numpy read-only diagnostic against trained LogReg linear logit (no sklearn call)."""
    cls_models = bundle.get("cls_models")
    b_names = bundle.get("feature_names")
    if not isinstance(cls_models, Mapping) or not isinstance(b_names, Sequence):
        return None
    lr_pipe = cls_models.get("logistic_regression")
    if lr_pipe is None or not hasattr(lr_pipe, "named_steps"):
        return None

    scaler = lr_pipe.named_steps.get("scaler")
    model = lr_pipe.named_steps.get("model")
    if scaler is None or model is None:
        return None
    mean_ = getattr(scaler, "mean_", None)
    scale_ = getattr(scaler, "scale_", None)
    coef_ = getattr(model, "coef_", None)
    intercept_ = getattr(model, "intercept_", None)
    if mean_ is None or scale_ is None or coef_ is None or intercept_ is None:
        return None

    fmap = _coerce_feature_mapping(feature_row, feature_names=b_names)
    if not all(name in fmap for name in b_names):
        return None

    vec = np.empty(len(b_names), dtype=np.float64)
    for i, name in enumerate(b_names):
        val, _ = _sanitize_signed(fmap[name], cap=1e6)
        vec[i] = float(mean_[i]) if val is None else val

    safe_scale = np.where(np.abs(scale_) > 1e-12, scale_, 1.0)
    z = (vec - np.asarray(mean_, dtype=np.float64)) / safe_scale
    w = np.asarray(coef_[0], dtype=np.float64)
    contribs = z * w
    logit = float(np.asarray(intercept_, dtype=np.float64)[0] + np.sum(contribs))
    if not math.isfinite(logit):
        return None
    clamped_logit = max(-60.0, min(60.0, logit))
    prob = 1.0 / (1.0 + math.exp(-clamped_logit))

    top_idx = np.argsort(-np.abs(contribs))[:5]
    top_features = [
        {
            "feature": str(b_names[int(i)]),
            "logit_contribution": round(float(contribs[int(i)]), 4),
        }
        for i in top_idx
        if math.isfinite(float(contribs[int(i)]))
    ]
    return {
        "model": "logistic_regression_linear_reference",
        "logit": round(logit, 4),
        "probability": round(prob, 4),
        "top_linear_features": top_features,
    }


def decompose_node_risk(
    *,
    glofas_discharge_drop: Any = 0.0,
    era5_precip_deficit: Any = 0.0,
    temperature_anomaly: Any = 0.0,
    seasonal_shallowing: Any = 0.0,
    node_id: str | None = None,
    as_of_date: str | None = None,
    bundle_path: str | Path | None = None,
    expected_bundle_sha256: str | None = None,
    include_applicability_boundary: bool = True,
    include_bundle_metadata: bool = True,
    source_mode: str = "direct_drivers",
    extra_sanitized_fields: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Decompose per-node shallowing risk into additive 0-100 hydro-meteorological factors.

    All 4 adverse drivers are non-negative ("higher = greater risk"); negative values denote
    favorable conditions and contribute 0.0 risk points. None/NaN/Inf are sanitized safely.
    """
    raw_inputs: dict[str, Any] = {
        "glofas_discharge_drop": glofas_discharge_drop,
        "era5_precip_deficit": era5_precip_deficit,
        "temperature_anomaly": temperature_anomaly,
        "seasonal_shallowing": seasonal_shallowing,
    }

    sanitized_fields: list[str] = list(extra_sanitized_fields or ())
    clean_values: list[float] = []
    intensities: list[float] = []
    exact_points: list[float] = []

    for spec in FACTOR_SPECS:
        val, was_sanitized = _sanitize_adverse_driver(raw_inputs[spec.id])
        if was_sanitized:
            sanitized_fields.append(spec.id)
        intensity = _saturating_response(val, spec.tau)
        pts = round(spec.max_points * intensity, POINT_DECIMALS)
        # Defensive clamp preserving [0.0, max_points]
        pts = min(spec.max_points, max(0.0, pts))
        clean_values.append(val)
        intensities.append(intensity)
        exact_points.append(pts)

    total_score = round(sum(exact_points), POINT_DECIMALS)
    total_score = min(100.0, max(0.0, total_score))
    total_int = int(round(total_score))
    display_ints = _reconcile_display_ints(
        exact_points,
        [spec.max_points for spec in FACTOR_SPECS],
        total_int,
    )

    factors_list: list[dict[str, Any]] = []
    factors_by_id: dict[str, float] = {}
    for idx, spec in enumerate(FACTOR_SPECS):
        pts = exact_points[idx]
        share_pct = round((pts / total_score) * 100.0, 2) if total_score > 0.0 else 0.0
        factors_list.append(
            {
                "id": spec.id,
                "label_ru": spec.label_ru,
                "label_en": spec.label_en,
                "unit": spec.unit,
                "input_value": round(clean_values[idx], 6),
                "normalized_intensity": round(intensities[idx], 6),
                "max_points": spec.max_points,
                "points": pts,
                "display_points_int": display_ints[idx],
                "share_of_risk_pct": share_pct,
            }
        )
        factors_by_id[spec.id] = pts

    dominant_factor_id: str | None = None
    if total_score > 0.0:
        best_idx = max(range(len(FACTOR_SPECS)), key=lambda i: (exact_points[i], -i))
        dominant_factor_id = FACTOR_SPECS[best_idx].id

    factors_sum = round(sum(exact_points), POINT_DECIMALS)
    abs_diff = abs(sum(exact_points) - total_score)
    int_sum = sum(display_ints)
    int_diff = abs(int_sum - total_int)
    band_en, band_ru = _risk_band(total_score)
    sanitized_sorted = sorted(set(sanitized_fields))

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD_ID,
        "node_id": None if node_id is None else str(node_id),
        "as_of_date": None if as_of_date is None else str(as_of_date),
        "risk_score_0_100": total_score,
        "risk_score_int": total_int,
        "risk_band": band_en,
        "risk_band_ru": band_ru,
        "dominant_factor_id": dominant_factor_id,
        "summary_ru": _format_summary_ru(total_int, factors_list),
        "factors": factors_list,
        "factors_by_id": factors_by_id,
        "sum_check": {
            "factors_sum": factors_sum,
            "abs_diff": float(f"{abs_diff:.12f}"),
            "int_factors_sum": int_sum,
            "int_abs_diff": int_diff,
            "consistent": (abs_diff <= SUM_CONSISTENCY_TOL) and (int_diff == 0),
        },
        "input_hygiene": {
            "source_mode": source_mode,
            "sanitized_fields": sanitized_sorted,
            "all_inputs_finite": len(sanitized_sorted) == 0,
        },
        "fgis_write_back": False,
        "pdn_152fz_processed": False,
        "provenance": "MODEL",
    }

    if include_bundle_metadata:
        result["model_bundle"] = get_model_bundle_metadata(
            bundle_path,
            expected_sha256=expected_bundle_sha256,
        )

    if include_applicability_boundary:
        result["applicability_boundary"] = build_applicability_boundary_block()

    return result


def explain_node_risk(
    *,
    drivers: Mapping[str, Any] | None = None,
    feature_row: Mapping[str, Any] | Sequence[float] | np.ndarray | None = None,
    forecast_row: Mapping[str, Any] | None = None,
    water_drop_cm: Any = 0.0,
    node_id: str | None = None,
    as_of_date: str | None = None,
    bundle: Mapping[str, Any] | None = None,
    bundle_path: str | Path | None = None,
    expected_bundle_sha256: str | None = None,
    include_applicability_boundary: bool = True,
    include_bundle_metadata: bool = True,
) -> dict[str, Any]:
    """Unified integration helper accepting direct drivers, feature rows, or forecast rows.

    Does not mutate any input dict or bundle, and never mutates ``ml/forecast_model.py``.
    """
    sanitized_extra: list[str] = []
    resolved_node_id = node_id
    resolved_as_of = as_of_date

    if forecast_row is not None:
        if resolved_node_id is None and forecast_row.get("node_id") is not None:
            resolved_node_id = str(forecast_row["node_id"])
        if resolved_as_of is None and forecast_row.get("as_of_date") is not None:
            resolved_as_of = str(forecast_row["as_of_date"])
        extracted, sanitized_extra = extract_drivers_from_forecast_row(
            forecast_row,
            water_drop_cm=water_drop_cm,
            feature_row=feature_row,
        )
        mode = "forecast_row_with_features" if feature_row is not None else "forecast_row"
    elif feature_row is not None:
        extracted, sanitized_extra = extract_drivers_from_features(feature_row)
        mode = "feature_row"
    elif drivers is not None:
        extracted = {
            key: drivers.get(key, 0.0)
            for key in FACTOR_ORDER
        }
        mode = "direct_drivers"
    else:
        extracted = {key: 0.0 for key in FACTOR_ORDER}
        mode = "default_zero"

    result = decompose_node_risk(
        glofas_discharge_drop=extracted["glofas_discharge_drop"],
        era5_precip_deficit=extracted["era5_precip_deficit"],
        temperature_anomaly=extracted["temperature_anomaly"],
        seasonal_shallowing=extracted["seasonal_shallowing"],
        node_id=resolved_node_id,
        as_of_date=resolved_as_of,
        bundle_path=bundle_path,
        expected_bundle_sha256=expected_bundle_sha256,
        include_applicability_boundary=include_applicability_boundary,
        include_bundle_metadata=include_bundle_metadata,
        source_mode=mode,
        extra_sanitized_fields=sanitized_extra,
    )

    if bundle is not None:
        if include_bundle_metadata:
            result["model_bundle"] = inspect_bundle_metadata(
                bundle_path=bundle_path,
                bundle=bundle,
                load_bundle=False,
                expected_sha256=expected_bundle_sha256,
            )
        if feature_row is not None:
            lin_ref = _compute_bundle_linear_reference(bundle, feature_row)
            if lin_ref is not None:
                result["bundle_linear_reference"] = lin_ref

    return result


def explain_region_forecast(
    region_forecast: Mapping[str, Any],
    *,
    water_drop_cm: Any = 0.0,
    feature_rows_by_node: Mapping[str, Mapping[str, Any] | Sequence[float] | np.ndarray] | None = None,
    bundle: Mapping[str, Any] | None = None,
    bundle_path: str | Path | None = None,
    expected_bundle_sha256: str | None = None,
) -> dict[str, Any]:
    """Attach local 0-100 XAI decompositions for every node in a region forecast (read-only)."""
    raw_nodes = region_forecast.get("nodes") or []
    bundle_meta = (
        inspect_bundle_metadata(
            bundle_path=bundle_path,
            bundle=bundle,
            load_bundle=False,
            expected_sha256=expected_bundle_sha256,
        )
        if bundle is not None
        else get_model_bundle_metadata(bundle_path, expected_sha256=expected_bundle_sha256)
    )
    boundary = build_applicability_boundary_block()

    node_explanations: list[dict[str, Any]] = []
    for node_fc in raw_nodes:
        nid = str(node_fc.get("node_id", ""))
        feat_row = feature_rows_by_node.get(nid) if feature_rows_by_node is not None else None
        exp = explain_node_risk(
            forecast_row=node_fc,
            feature_row=feat_row,
            water_drop_cm=water_drop_cm,
            bundle=bundle,
            bundle_path=bundle_path,
            expected_bundle_sha256=expected_bundle_sha256,
            include_applicability_boundary=False,
            include_bundle_metadata=False,
        )
        exp["model_bundle"] = copy.deepcopy(bundle_meta)
        exp["applicability_boundary"] = copy.deepcopy(boundary)
        node_explanations.append(exp)

    return {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD_ID,
        "region_id": region_forecast.get("region_id"),
        "as_of_date": region_forecast.get("as_of_date"),
        "nodes": node_explanations,
        "model_bundle": bundle_meta,
        "applicability_boundary": boundary,
        "fgis_write_back": False,
        "pdn_152fz_processed": False,
        "provenance": "MODEL",
    }
