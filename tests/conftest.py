"""Общие фикстуры.

Синтетический ряд построен детерминированно (фиксированный seed) и по структуре
похож на месячный прирост ИПЦ: слабая автокорреляция, выраженная сезонность с
январским и июльским пиками, летний провал. Это позволяет тестировать логику
без зависимости от внешних данных -- тесты обязаны проходить в CI, где файла с
данными Росстата нет.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

SEASON = 12


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(20260803)


@pytest.fixture(scope="session")
def seasonal_series(rng: np.random.Generator) -> list[float]:
    """120 месяцев ряда с сезонностью и AR(1)-шумом."""
    n = 120
    # январь и июль -- индексация тарифов, август -- плодоовощной провал
    pattern = np.array([0.9, 0.5, 0.4, 0.3, 0.2, 0.2, 0.6, -0.1, 0.1, 0.3, 0.4, 0.6])
    seasonal = np.tile(pattern, n // SEASON)

    noise = np.zeros(n)
    eps = rng.normal(0, 0.12, n)
    for t in range(1, n):
        noise[t] = 0.35 * noise[t - 1] + eps[t]

    return (seasonal + noise).round(4).tolist()


@pytest.fixture
def short_series() -> list[float]:
    """Слишком короткий ряд для сезонной модели."""
    return [0.5, 0.4, 0.6, 0.3, 0.5]


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)
