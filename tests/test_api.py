"""Тесты HTTP-слоя через TestClient.

Проверяются контракт и коды ответов, а не качество прогноза: за качество
отвечает бэктест, за арифметику -- тесты доменного слоя.
"""

from __future__ import annotations

import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "sarimax" in body["models"]


def test_openapi_schema_available(client):
    assert client.get("/openapi.json").status_code == 200


def test_forecast_happy_path(client, seasonal_series):
    r = client.post(
        "/forecast",
        json={"values": seasonal_series, "start": "2016-01-01", "horizon": 6, "model": "sarimax"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["forecast"]) == 6
    assert body["forecast"][0]["step"] == 1
    assert body["diagnostics"]["n_obs"] == len(seasonal_series)


def test_forecast_returns_future_dates(client, seasonal_series):
    r = client.post(
        "/forecast",
        json={"values": seasonal_series, "start": "2016-01-01", "horizon": 3, "model": "naive"},
    )
    dates = [p["date"] for p in r.json()["forecast"]]
    # 120 месяцев с 2016-01 -> последний факт 2025-12, прогноз с 2026-01
    assert dates == ["2026-01-01", "2026-02-01", "2026-03-01"]


def test_forecast_without_start_omits_dates(client, seasonal_series):
    r = client.post("/forecast", json={"values": seasonal_series, "model": "naive"})
    assert all(p["date"] is None for p in r.json()["forecast"])


def test_baseline_has_no_intervals(client, seasonal_series):
    r = client.post(
        "/forecast", json={"values": seasonal_series, "model": "seasonal_naive", "horizon": 4}
    )
    assert r.json()["forecast"][0]["lower"] is None


@pytest.mark.parametrize(
    "payload,reason",
    [
        ({"values": [1.0], "model": "naive"}, "ряд короче минимума"),
        ({"values": [1.0] * 30, "horizon": 0}, "горизонт ноль"),
        ({"values": [1.0] * 30, "horizon": 999}, "горизонт выше лимита"),
        ({"values": [1.0] * 30, "alpha": 1.5}, "alpha вне (0,1)"),
        ({"values": [1.0] * 10, "model": "sarimax"}, "мало данных для sarimax"),
        ({"values": [1.0] * 30, "model": "prophet"}, "модели нет в реестре"),
    ],
)
def test_invalid_requests_rejected_by_validation(client, payload, reason):
    r = client.post("/forecast", json=payload)
    assert r.status_code == 422, f"{reason}: {r.status_code} {r.text}"


def test_backtest_compares_models(client, seasonal_series):
    r = client.post(
        "/backtest",
        json={
            "values": seasonal_series,
            "horizon": 3,
            "models": ["seasonal_naive", "naive"],
            "min_train_size": 60,
            "step": 6,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert {s["model"] for s in body["scores"]} == {"seasonal_naive", "naive"}
    assert body["best_by_mase"] in {"seasonal_naive", "naive"}


def test_backtest_rejects_too_short_series(client):
    r = client.post("/backtest", json={"values": [1.0] * 30, "horizon": 3, "min_train_size": 60})
    assert r.status_code == 422


def test_seasonal_naive_beats_naive_on_seasonal_data(client, seasonal_series):
    """Содержательная проверка: на сезонном ряде сезонный бенчмарк должен выигрывать."""
    r = client.post(
        "/backtest",
        json={
            "values": seasonal_series,
            "horizon": 3,
            "models": ["seasonal_naive", "naive"],
            "min_train_size": 60,
            "step": 3,
        },
    )
    scores = {s["model"]: s["mase"] for s in r.json()["scores"]}
    assert scores["seasonal_naive"] < scores["naive"]
