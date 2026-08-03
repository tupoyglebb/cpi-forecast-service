"""Доменный слой: прогнозирование временных рядов.

Пакет не импортирует FastAPI, pydantic и вообще ничего из веб-стека. Его можно
использовать из ноутбука, из скрипта и из другого сервиса. Веб-слой (пакет
``app``) зависит от него, обратной зависимости нет.
"""

from .backtest import BacktestResult, FoldResult, rolling_origin_backtest
from .baselines import MeanForecaster, NaiveForecaster, SeasonalNaiveForecaster
from .metrics import coverage, mae, mase, rmse, smape
from .registry import MODEL_NAMES, UnknownModelError, get_model_factory
from .sarimax import ForecastResult, SarimaxForecaster, SarimaxOrder

__version__ = "0.1.0"

__all__ = [
    "BacktestResult",
    "FoldResult",
    "ForecastResult",
    "MODEL_NAMES",
    "MeanForecaster",
    "NaiveForecaster",
    "SarimaxForecaster",
    "SarimaxOrder",
    "SeasonalNaiveForecaster",
    "UnknownModelError",
    "coverage",
    "get_model_factory",
    "mae",
    "mase",
    "rmse",
    "rolling_origin_backtest",
    "smape",
]
