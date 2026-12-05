"""Единый интерфейс квантильных кандидатов."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ml.config import (ALL_QUANTILES, CATBOOST_L2_LEAF_REG, HIST_L2_REGULARIZATION,
                       HIST_MAX_LEAVES, LIGHTGBM_MIN_CHILD_SAMPLES, LIGHTGBM_NUM_LEAVES,
                       LINEAR_MAX_SAMPLES, LINEAR_REGULARIZATION, MODEL_TREES, SEED,
                       MODEL_LEARNING_RATE, MODEL_MAX_DEPTH,
                       XGBOOST_COLSAMPLE, XGBOOST_SUBSAMPLE)


@dataclass
class QuantileModel:
    name: str
    trees: int = MODEL_TREES
    jobs: int = 4
    max_depth: int = MODEL_MAX_DEPTH
    learning_rate: float = MODEL_LEARNING_RATE
    models: list[Any] = field(default_factory=list)
    lookup: dict[tuple[int, int, int], np.ndarray] = field(default_factory=dict)
    fallback: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> "QuantileModel":
        if len(X) != len(y) or len(y) == 0:
            raise ValueError("X и y должны иметь одинаковое ненулевое число строк")
        self.models = []
        if self.name in {"climatology", "persistence"}:
            river = X[:, -2].astype(int)
            horizon = X[:, -1].astype(int)
            day_bin = self._day_bin(X)
            for r in np.unique(river):
                for h in np.unique(horizon):
                    selected = (river == r) & (horizon == h)
                    self.fallback[(int(r), int(h))] = np.quantile(y[selected], ALL_QUANTILES)
                    for d in range(12):
                        local = selected & (np.minimum(abs(day_bin - d), 12 - abs(day_bin - d)) <= 1)
                        if np.count_nonzero(local) >= 20:
                            self.lookup[(int(r), int(h), d)] = np.quantile(y[local], ALL_QUANTILES)
            return self
        if self.name == "linear":
            from sklearn.linear_model import QuantileRegressor
            sample = np.arange(0, len(y), max(1, len(y) // LINEAR_MAX_SAMPLES))
            for tau in ALL_QUANTILES:
                model = QuantileRegressor(quantile=tau, alpha=LINEAR_REGULARIZATION, solver="highs")
                model.fit(X[sample], y[sample])
                self.models.append(model)
        elif self.name == "histgbr":
            from sklearn.ensemble import HistGradientBoostingRegressor
            for tau in ALL_QUANTILES:
                model = HistGradientBoostingRegressor(
                    loss="quantile", quantile=tau, max_iter=self.trees, max_leaf_nodes=HIST_MAX_LEAVES,
                    max_depth=self.max_depth, learning_rate=self.learning_rate,
                    l2_regularization=HIST_L2_REGULARIZATION, random_state=SEED,
                )
                model.fit(X, y)
                self.models.append(model)
        elif self.name == "lightgbm":
            from lightgbm import LGBMRegressor
            for tau in ALL_QUANTILES:
                model = LGBMRegressor(
                    objective="quantile", alpha=tau, n_estimators=self.trees,
                    max_depth=self.max_depth, num_leaves=LIGHTGBM_NUM_LEAVES, learning_rate=self.learning_rate,
                    min_child_samples=LIGHTGBM_MIN_CHILD_SAMPLES, verbosity=-1, random_state=SEED, n_jobs=self.jobs,
                )
                model.fit(X, y)
                self.models.append(model)
        elif self.name == "xgboost":
            from xgboost import XGBRegressor
            model = XGBRegressor(
                objective="reg:quantileerror", quantile_alpha=list(ALL_QUANTILES),
                n_estimators=self.trees, max_depth=self.max_depth, learning_rate=self.learning_rate,
                subsample=XGBOOST_SUBSAMPLE, colsample_bytree=XGBOOST_COLSAMPLE,
                tree_method="hist", n_jobs=self.jobs,
                random_state=SEED,
            )
            model.fit(X, y)
            self.models.append(model)
        elif self.name == "catboost":
            from catboost import CatBoostRegressor
            loss = "MultiQuantile:alpha=" + ",".join(str(tau) for tau in ALL_QUANTILES)
            model = CatBoostRegressor(
                loss_function=loss, iterations=self.trees, depth=self.max_depth,
                learning_rate=self.learning_rate, l2_leaf_reg=CATBOOST_L2_LEAF_REG,
                thread_count=self.jobs,
                random_seed=SEED, verbose=False, allow_writing_files=False,
            )
            model.fit(X, y)
            self.models.append(model)
        else:
            raise ValueError(f"Неизвестный кандидат: {self.name}")
        return self

    @staticmethod
    def _day_bin(X: np.ndarray) -> np.ndarray:
        angle = np.arctan2(X[:, -4], X[:, -3])
        return np.floor(((angle % (2 * np.pi)) / (2 * np.pi)) * 12).astype(int) % 12

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        if self.name in {"climatology", "persistence"}:
            river, horizon, day_bin = X[:, -2].astype(int), X[:, -1].astype(int), self._day_bin(X)
            result = np.empty((len(X), len(ALL_QUANTILES)))
            for i, (r, h, d) in enumerate(zip(river, horizon, day_bin)):
                quantiles = self.lookup.get((int(r), int(h), int(d)), self.fallback.get((int(r), int(h))))
                if quantiles is None:
                    raise ValueError(f"Нет климатологии для реки {r}, горизонта {h}")
                result[i] = quantiles
            if self.name == "persistence":
                # Медиана persistence равна текущему расходу, хвосты основаны на прошлых изменениях.
                result -= result[:, [ALL_QUANTILES.index(0.5)]]
            return result
        if not self.models:
            raise ValueError(f"Модель {self.name} ещё не обучена")
        if self.name in {"xgboost", "catboost"}:
            prediction = np.asarray(self.models[0].predict(X))
        else:
            prediction = np.column_stack([model.predict(X) for model in self.models])
        return np.maximum.accumulate(prediction, axis=1)
