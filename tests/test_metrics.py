from __future__ import annotations

import numpy as np
import pytest

from forecasting.metrics import coverage, mae, mase, rmse, smape


def test_perfect_forecast_gives_zero_error():
    y = [1.0, 2.0, 3.0]
    assert mae(y, y) == 0.0
    assert rmse(y, y) == 0.0
    assert smape(y, y) == 0.0


def test_mae_and_rmse_known_values():
    y_true = [0.0, 0.0, 0.0]
    y_pred = [1.0, -1.0, 2.0]
    assert mae(y_true, y_pred) == pytest.approx(4 / 3)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(6 / 3))


def test_rmse_penalises_large_errors_more_than_mae():
    y_true = [0.0] * 4
    concentrated = [4.0, 0.0, 0.0, 0.0]
    spread = [1.0, 1.0, 1.0, 1.0]
    assert mae(y_true, concentrated) == mae(y_true, spread)
    assert rmse(y_true, concentrated) > rmse(y_true, spread)


def test_mase_equals_one_when_error_matches_naive_scale():
    """MASE = 1 ровно тогда, когда модель ошибается так же, как бенчмарк.

    Берём ряд, у которого средняя абсолютная разность соседних значений равна 1,
    и прогноз, ошибающийся ровно на 1. Это калибровка шкалы: всё, что ниже
    единицы, лучше наивного прогноза.
    """
    train = [float(i % 2) for i in range(60)]  # 0,1,0,1,... -> scale = 1.0
    assert mase([5.0, 5.0], [6.0, 4.0], train, season_length=1) == pytest.approx(1.0)


def test_mase_below_one_means_better_than_benchmark():
    train = [float(i % 2) for i in range(60)]
    assert mase([5.0], [5.25], train, season_length=1) == pytest.approx(0.25)


def test_mase_perfect_forecast_is_zero():
    train = [float(i % 2) for i in range(60)]
    assert mase([5.0], [5.0], train, season_length=1) == pytest.approx(0.0)


def test_mase_scale_uses_seasonal_lag():
    train = list(np.tile([1.0, 5.0], 30))
    y_true = [1.0, 5.0]
    y_pred = [2.0, 6.0]
    # при season_length=2 сезонный лаг даёт нулевые разности -> ошибка
    with pytest.raises(ValueError, match="масштаб"):
        mase(y_true, y_pred, train, season_length=2)


def test_mase_falls_back_to_lag_one_on_short_train():
    train = [1.0, 3.0, 5.0]
    result = mase([7.0], [7.0], train, season_length=12)
    assert result == pytest.approx(0.0)


def test_smape_is_bounded_and_symmetric():
    assert smape([1.0], [3.0]) == pytest.approx(smape([3.0], [1.0]))
    assert 0 <= smape([1.0, 2.0], [5.0, 0.1]) <= 200


def test_coverage_counts_inclusive_bounds():
    assert coverage([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1.0, 1.0, 10.0]) == pytest.approx(2 / 3)


@pytest.mark.parametrize("fn", [mae, rmse, smape])
def test_shape_mismatch_raises(fn):
    with pytest.raises(ValueError, match="shape mismatch"):
        fn([1.0, 2.0], [1.0])


@pytest.mark.parametrize("fn", [mae, rmse])
def test_empty_input_raises(fn):
    with pytest.raises(ValueError, match="empty"):
        fn([], [])
