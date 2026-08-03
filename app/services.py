"""Слой приложения: связывает схемы API с доменной логикой.

Роутеры не вызывают ``forecasting`` напрямую -- они вызывают эти функции.
Благодаря этому бизнес-сценарий ("посчитать прогноз", "сравнить модели")
тестируется без поднятия HTTP-сервера, а роутер остаётся тонким.
"""

from __future__ import annotations

import pandas as pd

from app.schemas import (
    BacktestRequest,
    BacktestResponse,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    ModelScore,
)
from forecasting import get_model_factory, rolling_origin_backtest

__all__ = ["make_forecast", "run_backtest"]


def _future_dates(start: str | None, freq: str, n_obs: int, horizon: int) -> list[str | None]:
    if start is None:
        return [None] * horizon
    idx = pd.date_range(start=start, periods=n_obs + horizon, freq=freq)
    return [d.date().isoformat() for d in idx[n_obs:]]


def make_forecast(req: ForecastRequest) -> ForecastResponse:
    factory = get_model_factory(req.model, season_length=req.season_length)
    model = factory()
    model.fit(req.values)

    try:
        out = model.predict(req.horizon, alpha=req.alpha)
    except TypeError:
        # бенчмарки не строят интервалы и не принимают alpha
        out = model.predict(req.horizon)

    dates = _future_dates(req.start, req.freq, len(req.values), req.horizon)

    if hasattr(out, "point"):
        points = [
            ForecastPoint(
                step=i + 1,
                date=dates[i],
                point=float(out.point[i]),
                lower=float(out.lower[i]),
                upper=float(out.upper[i]),
            )
            for i in range(req.horizon)
        ]
        diagnostics = out.diagnostics or None
    else:
        points = [
            ForecastPoint(step=i + 1, date=dates[i], point=float(out[i]))
            for i in range(req.horizon)
        ]
        diagnostics = None

    return ForecastResponse(
        model=req.model,
        horizon=req.horizon,
        alpha=req.alpha,
        forecast=points,
        diagnostics=diagnostics,
    )


def run_backtest(req: BacktestRequest) -> BacktestResponse:
    scores: list[ModelScore] = []

    for name in req.models:
        factory = get_model_factory(name, season_length=req.season_length)
        result = rolling_origin_backtest(
            factory,
            req.values,
            horizon=req.horizon,
            min_train_size=req.min_train_size,
            step=req.step,
            season_length=req.season_length,
            model_name=name,
            keep_folds=False,
        )
        scores.append(
            ModelScore(
                model=name,
                n_folds=result.n_folds,
                n_diverged=result.n_failed + result.n_nonfinite,
                reliability=result.reliability,
                mae=result.metrics["mae"],
                rmse=result.metrics["rmse"],
                smape=result.metrics["smape"],
                mase=result.metrics["mase"],
                coverage=result.metrics.get("coverage"),
            )
        )

    best = min(scores, key=lambda s: s.mase)
    return BacktestResponse(
        horizon=req.horizon,
        min_train_size=req.min_train_size,
        step=req.step,
        scores=scores,
        best_by_mase=best.model,
    )
