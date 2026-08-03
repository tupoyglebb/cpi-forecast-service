"""Тесты путей обработки ошибок.

Важны не меньше happy path: сервис, который на любую проблему отдаёт 500 без
объяснения, невозможно эксплуатировать.
"""

from __future__ import annotations

import pytest

from forecasting.registry import MODEL_NAMES, UnknownModelError, get_model_factory


def test_registry_lists_all_models():
    assert set(MODEL_NAMES) == {"naive", "seasonal_naive", "mean", "sarimax"}


def test_registry_returns_fresh_instance_each_call():
    factory = get_model_factory("naive")
    assert factory() is not factory()


def test_registry_passes_season_length():
    model = get_model_factory("seasonal_naive", season_length=4)()
    assert model.season_length == 4


def test_unknown_model_raises_with_helpful_message():
    with pytest.raises(UnknownModelError, match="доступны"):
        get_model_factory("prophet")


def test_internal_failure_returns_500_not_traceback(client, monkeypatch, seasonal_series):
    """Неожиданное исключение внутри модели -> 500 с сообщением, а не падение процесса."""
    import app.main as main

    def boom(_req):
        raise ZeroDivisionError("оптимизатор развалился")

    monkeypatch.setattr(main, "make_forecast", boom)
    r = client.post("/forecast", json={"values": seasonal_series, "model": "naive"})
    assert r.status_code == 500
    assert "не удалось построить прогноз" in r.json()["detail"]


def test_backtest_internal_failure_returns_500(client, monkeypatch, seasonal_series):
    import app.main as main

    def boom(_req):
        raise ZeroDivisionError("что-то пошло не так")

    monkeypatch.setattr(main, "run_backtest", boom)
    r = client.post(
        "/backtest",
        json={"values": seasonal_series, "horizon": 3, "min_train_size": 60},
    )
    assert r.status_code == 500


def test_domain_value_error_becomes_422(client, monkeypatch, seasonal_series):
    """ValueError из доменного слоя -- это ошибка входных данных, а не сбой сервиса."""
    import app.main as main

    def bad_input(_req):
        raise ValueError("ряд не годится")

    monkeypatch.setattr(main, "make_forecast", bad_input)
    r = client.post("/forecast", json={"values": seasonal_series, "model": "naive"})
    assert r.status_code == 422
    assert r.json()["detail"] == "ряд не годится"


def test_unknown_model_from_domain_becomes_400(client, monkeypatch, seasonal_series):
    import app.main as main

    def unknown(_req):
        raise UnknownModelError("нет такой модели")

    monkeypatch.setattr(main, "make_forecast", unknown)
    r = client.post("/forecast", json={"values": seasonal_series, "model": "naive"})
    assert r.status_code == 400
