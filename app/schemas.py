"""Pydantic-схемы: контракт API.

Здесь и только здесь описано, что сервис принимает и что возвращает. Валидация
происходит до вызова доменного кода, поэтому в ``forecasting`` не приходит
мусор: длина ряда, диапазон горизонта и допустимые имена моделей проверены.

По этим же классам FastAPI генерирует OpenAPI-схему и интерактивную
документацию на /docs.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from forecasting import MODEL_NAMES

ModelName = Literal["naive", "seasonal_naive", "mean", "sarimax"]

MAX_SERIES_LENGTH = 2000
MAX_HORIZON = 24


class SeriesPayload(BaseModel):
    """Временной ряд: значения и (опционально) дата первого наблюдения."""

    values: Annotated[list[float], Field(min_length=2, max_length=MAX_SERIES_LENGTH)]
    start: str | None = Field(
        default=None,
        description="Дата первого наблюдения в ISO-формате, например 2015-01-01.",
        examples=["2015-01-01"],
    )
    freq: Literal["MS", "QS", "AS"] = Field(
        default="MS", description="Частота: MS -- месяц, QS -- квартал, AS -- год."
    )
    season_length: int = Field(
        default=12, ge=1, le=52, description="Период сезонности (12 для месячных данных)."
    )

    @field_validator("values")
    @classmethod
    def _finite(cls, v: list[float]) -> list[float]:
        import math

        bad = [i for i, x in enumerate(v) if not math.isfinite(x)]
        if bad:
            raise ValueError(f"ряд содержит NaN/inf в позициях {bad[:5]}")
        return v


class ForecastRequest(SeriesPayload):
    horizon: int = Field(default=3, ge=1, le=MAX_HORIZON)
    model: ModelName = "sarimax"
    alpha: float = Field(
        default=0.05, gt=0, lt=1, description="1 - alpha даёт номинальный уровень интервала."
    )

    @model_validator(mode="after")
    def _enough_data(self) -> ForecastRequest:
        if self.model == "sarimax" and len(self.values) < max(2 * self.season_length, 24):
            raise ValueError(
                f"для sarimax при season_length={self.season_length} нужно минимум "
                f"{max(2 * self.season_length, 24)} наблюдений, получено {len(self.values)}"
            )
        if self.model == "seasonal_naive" and len(self.values) < self.season_length:
            raise ValueError(f"для seasonal_naive нужно минимум {self.season_length} наблюдений")
        return self

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "values": [0.9, 0.6, 0.5, 0.3, 0.1, 0.2, 0.4, 0.1, 0.3, 0.5, 0.6, 0.8] * 5,
                    "start": "2019-01-01",
                    "horizon": 6,
                    "model": "sarimax",
                }
            ]
        }
    }


class ForecastPoint(BaseModel):
    step: int
    date: str | None = None
    point: float
    lower: float | None = None
    upper: float | None = None


class ForecastResponse(BaseModel):
    model: ModelName
    horizon: int
    alpha: float
    forecast: list[ForecastPoint]
    diagnostics: dict[str, float] | None = Field(
        default=None,
        description="AIC/BIC и p-value теста Льюнга-Бокса на остатках (только для sarimax).",
    )


class BacktestRequest(SeriesPayload):
    horizon: int = Field(default=3, ge=1, le=MAX_HORIZON)
    models: list[ModelName] = Field(
        default_factory=lambda: ["seasonal_naive", "sarimax"],
        min_length=1,
        description="Модели для сравнения. Всегда включайте бенчмарк.",
    )
    min_train_size: int = Field(default=60, ge=2)
    step: int = Field(default=1, ge=1, le=12)

    @model_validator(mode="after")
    def _long_enough(self) -> BacktestRequest:
        need = self.min_train_size + self.horizon
        if len(self.values) < need:
            raise ValueError(
                f"для бэктеста нужно минимум {need} наблюдений "
                f"(min_train_size + horizon), получено {len(self.values)}"
            )
        return self


class ModelScore(BaseModel):
    model: str
    n_folds: int
    n_diverged: int = Field(
        default=0,
        description=(
            "Фолды, отброшенные из-за нечислового прогноза или ошибки обучения. "
            "Больше нуля -- модель нестабильна, и метрика посчитана по подвыборке."
        ),
    )
    reliability: float = Field(
        default=1.0, ge=0, le=1, description="Доля фолдов, давших пригодный прогноз."
    )
    mae: float
    rmse: float
    smape: float
    mase: float
    coverage: float | None = None


class BacktestResponse(BaseModel):
    horizon: int
    min_train_size: int
    step: int
    scores: list[ModelScore]
    best_by_mase: str
    note: str = (
        "MASE < 1 означает, что модель точнее сезонно-наивного бенчмарка на обучающей выборке. "
        "Валидация -- rolling origin: модель никогда не видит данных позже точки прогноза."
    )


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    models: list[str] = Field(default_factory=lambda: list(MODEL_NAMES))


class ErrorResponse(BaseModel):
    detail: str
