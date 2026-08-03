"""Наивные бенчмарки.

Любая заявка "модель работает" бессмысленна без бенчмарка. Для месячного ряда
с сезонностью минимальная планка -- сезонно-наивный прогноз: он бесплатен,
не имеет параметров и на макрорядах регулярно обыгрывает неаккуратно
настроенную ARIMA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["NaiveForecaster", "SeasonalNaiveForecaster", "MeanForecaster"]


@dataclass
class _Fitted:
    values: np.ndarray


class NaiveForecaster:
    """y[T+h] = y[T]. Случайное блуждание без сноса."""

    name = "naive"

    def fit(self, y) -> NaiveForecaster:
        y = np.asarray(y, dtype=float)
        if y.size == 0:
            raise ValueError("empty series")
        self._fitted = _Fitted(y)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        return np.repeat(self._fitted.values[-1], horizon)


class SeasonalNaiveForecaster:
    """y[T+h] = y[T+h-m]. Основной бенчмарк для месячных данных (m=12)."""

    name = "seasonal_naive"

    def __init__(self, season_length: int = 12) -> None:
        if season_length < 1:
            raise ValueError("season_length must be >= 1")
        self.season_length = season_length

    def fit(self, y) -> SeasonalNaiveForecaster:
        y = np.asarray(y, dtype=float)
        if y.size < self.season_length:
            raise ValueError(f"нужно минимум {self.season_length} наблюдений, получено {y.size}")
        self._fitted = _Fitted(y)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        m = self.season_length
        last_season = self._fitted.values[-m:]
        # индекс h-го шага внутри последнего наблюдённого сезонного цикла
        idx = [(h % m) for h in range(horizon)]
        return last_season[idx]


class MeanForecaster:
    """y[T+h] = mean(y). Полезен как нижняя граница для стационарных рядов."""

    name = "mean"

    def fit(self, y) -> MeanForecaster:
        y = np.asarray(y, dtype=float)
        if y.size == 0:
            raise ValueError("empty series")
        self._fitted = _Fitted(y)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        return np.repeat(float(np.mean(self._fitted.values)), horizon)
