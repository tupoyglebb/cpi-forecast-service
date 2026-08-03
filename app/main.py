"""Точка входа FastAPI.

Роутеры тонкие: разобрать запрос (это уже сделал pydantic), вызвать сценарий из
``app.services``, вернуть схему ответа. Никакой статистики здесь нет.

Запуск локально:
    uvicorn app.main:app --reload
Документация: http://localhost:8000/docs
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

from app.schemas import (
    BacktestRequest,
    BacktestResponse,
    ErrorResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
)
from app.services import make_forecast, run_backtest
from forecasting import UnknownModelError, __version__

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Time Series Forecasting Service",
    version=__version__,
    summary="Прогнозирование временных рядов с честным rolling-origin бэктестом.",
    description=(
        "Сервис принимает произвольный временной ряд и возвращает прогноз с предиктивным "
        "интервалом, либо сравнение моделей на скользящем начале координат. "
        "Демо-датасет -- месячный прирост ИПЦ России; сама модель к нему не привязана.\n\n"
        "**Ограничения.** Модели одномерные, экзогенные регрессоры не используются, "
        "структурные сдвиги явно не моделируются. Подробности -- в README."
    ),
)


@app.exception_handler(UnknownModelError)
async def _unknown_model_handler(_request, exc: UnknownModelError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Проверка живости. Используется healthcheck-ом Docker и оркестратором."""
    return HealthResponse(version=__version__)


@app.post(
    "/forecast",
    response_model=ForecastResponse,
    responses={422: {"model": ErrorResponse}, 400: {"model": ErrorResponse}},
    tags=["forecast"],
)
def forecast(request: ForecastRequest) -> ForecastResponse:
    """Прогноз на ``horizon`` шагов вперёд.

    Сервис не хранит состояние: модель обучается на присланном ряде и после
    ответа выбрасывается. Это делает сервис горизонтально масштабируемым и
    снимает вопрос протухания сохранённых весов.
    """
    try:
        return make_forecast(request)
    except UnknownModelError:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("forecast failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"не удалось построить прогноз: {exc}",
        ) from exc


@app.post(
    "/backtest",
    response_model=BacktestResponse,
    responses={422: {"model": ErrorResponse}, 400: {"model": ErrorResponse}},
    tags=["forecast"],
)
def backtest(request: BacktestRequest) -> BacktestResponse:
    """Сравнение моделей на скользящем начале координат.

    Возвращает MAE, RMSE, sMAPE и MASE по каждой модели. Всегда включайте в
    список бенчмарк (``seasonal_naive``): без него метрики не с чем сопоставить.
    """
    try:
        return run_backtest(request)
    except UnknownModelError:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("backtest failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"не удалось выполнить бэктест: {exc}",
        ) from exc
