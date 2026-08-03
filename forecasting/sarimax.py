"""Обёртка над statsmodels SARIMAX с единым интерфейсом fit/predict.

Интерфейс намеренно совпадает с бенчмарками из ``baselines``: бэктест и API
работают с любой моделью, не зная, что внутри. Это же позволяет добавить
новую модель (ETS, Theta, градиентный бустинг на лагах), не трогая ни
бэктест, ни веб-слой.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

__all__ = ["SarimaxForecaster", "SarimaxOrder", "ForecastResult"]


@dataclass(frozen=True)
class SarimaxOrder:
    """Порядки (p, d, q) x (P, D, Q, m).

    Значения по умолчанию -- (1,0,1)(1,0,1)_12 -- выбраны не произвольно: на
    месячном приросте ИПЦ России (2000--2026) эта спецификация показала лучший
    MASE на горизонтах 3 и 6 месяцев при rolling-origin валидации. Таблица
    сравнения -- в README.

    d = 0 по умолчанию потому, что месячный прирост уже является первой
    разностью логарифма уровня цен и стационарен; дополнительное
    дифференцирование только добавило бы шума.
    """

    p: int = 1
    d: int = 0
    q: int = 1
    P: int = 1
    D: int = 0
    Q: int = 1
    m: int = 12

    def __post_init__(self) -> None:
        for name in ("p", "d", "q", "P", "D", "Q"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} должен быть >= 0")
        if self.m < 1:
            raise ValueError("m должен быть >= 1")

    @property
    def order(self) -> tuple[int, int, int]:
        return (self.p, self.d, self.q)

    @property
    def seasonal_order(self) -> tuple[int, int, int, int]:
        return (self.P, self.D, self.Q, self.m)


@dataclass
class ForecastResult:
    """Точечный прогноз и предиктивный интервал."""

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alpha: float = 0.05
    diagnostics: dict = field(default_factory=dict)


class SarimaxForecaster:
    """SARIMAX с опциональными экзогенными регрессорами.

    Экзогенные переменные поддержаны на уровне интерфейса, но в демо-конфигурации
    не используются: честно оценить вклад, например, ключевой ставки требует
    отдельной работы (лаги, эндогенность, прогноз самого регрессора на горизонт).
    См. раздел "Ограничения" в README.
    """

    name = "sarimax"

    def __init__(
        self,
        order: SarimaxOrder | None = None,
        *,
        trend: str | None = "c",
        enforce_stationarity: bool = False,
        enforce_invertibility: bool = False,
    ) -> None:
        self.order = order or SarimaxOrder()
        self.trend = trend
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility
        self._res = None
        self._y: np.ndarray | None = None
        self._converged: bool | None = None

    def fit(self, y, exog=None) -> SarimaxForecaster:
        y = np.asarray(y, dtype=float)
        min_obs = max(2 * self.order.m, 24)
        if y.size < min_obs:
            raise ValueError(
                f"нужно минимум {min_obs} наблюдений для сезонной модели с m={self.order.m}, "
                f"получено {y.size}"
            )
        if not np.isfinite(y).all():
            raise ValueError("ряд содержит NaN или inf")

        model = SARIMAX(
            y,
            exog=exog,
            order=self.order.order,
            seasonal_order=self.order.seasonal_order,
            trend=self.trend,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility,
        )

        # Предупреждения statsmodels не глушим молча: несошедшийся оптимизатор --
        # это факт о качестве оценки, и потребитель прогноза должен его видеть.
        # Перехватываем и выносим в диагностику вместо вывода в stderr.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self._res = model.fit(disp=False)

        self._converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        self._y = y
        return self

    def predict(self, horizon: int, exog=None, alpha: float = 0.05) -> ForecastResult:
        if self._res is None:
            raise RuntimeError("модель не обучена: сначала вызовите fit()")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")

        fc = self._res.get_forecast(steps=horizon, exog=exog)
        ci = fc.conf_int(alpha=alpha)
        ci = np.asarray(ci)
        return ForecastResult(
            point=np.asarray(fc.predicted_mean, dtype=float),
            lower=ci[:, 0].astype(float),
            upper=ci[:, 1].astype(float),
            alpha=alpha,
            diagnostics=self.diagnostics(),
        )

    def diagnostics(self) -> dict:
        """AIC/BIC и тест Льюнга-Бокса на автокорреляцию остатков.

        Значимый Льюнг-Бокс (p < 0.05) означает, что в остатках осталась
        структура и спецификация модели неполна.
        """
        if self._res is None:
            raise RuntimeError("модель не обучена")

        from statsmodels.stats.diagnostic import acorr_ljungbox

        lags = min(self.order.m, max(1, len(self._y) // 5))
        lb = acorr_ljungbox(self._res.resid, lags=[lags], return_df=True)
        return {
            "aic": float(self._res.aic),
            "bic": float(self._res.bic),
            "ljung_box_lag": int(lags),
            "ljung_box_pvalue": float(lb["lb_pvalue"].iloc[0]),
            "n_obs": int(len(self._y)),
            # 1.0 -- оптимизатор сошёлся; 0.0 -- нет, и к оценкам параметров
            # (а значит и к ширине интервалов) стоит относиться с осторожностью
            "converged": float(bool(self._converged)),
        }

    def residuals(self) -> np.ndarray:
        """Остатки обученной модели.

        Публичный доступ нужен для диагностики из ноутбука и скриптов, чтобы
        им не приходилось лезть во внутренности statsmodels через приватные
        атрибуты обёртки.
        """
        if self._res is None:
            raise RuntimeError("модель не обучена")
        return np.asarray(self._res.resid, dtype=float)

    def summary(self) -> str:
        if self._res is None:
            raise RuntimeError("модель не обучена")
        return str(self._res.summary())


def to_series(values, start: str, freq: str = "MS") -> pd.Series:
    """Список чисел -> pandas.Series с датовым индексом."""
    idx = pd.date_range(start=start, periods=len(values), freq=freq)
    return pd.Series(np.asarray(values, dtype=float), index=idx)
