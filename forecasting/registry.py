"""Реестр моделей.

Единственное место, где имя модели из запроса превращается в объект. Веб-слой
о конкретных классах не знает вообще -- он передаёт строку и получает фабрику.
Добавление новой модели не требует правок в API.
"""

from __future__ import annotations

from collections.abc import Callable

from .baselines import MeanForecaster, NaiveForecaster, SeasonalNaiveForecaster
from .sarimax import SarimaxForecaster, SarimaxOrder

__all__ = ["MODEL_NAMES", "get_model_factory", "UnknownModelError"]


class UnknownModelError(KeyError):
    """Запрошена модель, которой нет в реестре."""


_REGISTRY: dict[str, Callable[..., object]] = {
    "naive": lambda season_length=12, **_: NaiveForecaster(),
    "seasonal_naive": lambda season_length=12, **_: SeasonalNaiveForecaster(
        season_length=season_length
    ),
    "mean": lambda season_length=12, **_: MeanForecaster(),
    "sarimax": lambda season_length=12, order=None, **_: SarimaxForecaster(
        order=order or SarimaxOrder(m=season_length)
    ),
}

MODEL_NAMES = tuple(_REGISTRY)


def get_model_factory(name: str, **kwargs) -> Callable[[], object]:
    """Возвращает фабрику: вызов даёт новый необученный экземпляр модели."""
    try:
        builder = _REGISTRY[name]
    except KeyError as exc:
        raise UnknownModelError(
            f"неизвестная модель {name!r}; доступны: {', '.join(MODEL_NAMES)}"
        ) from exc
    return lambda: builder(**kwargs)
