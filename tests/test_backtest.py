"""Тесты бэктеста.

Главный из них -- ``test_no_lookahead``: он проверяет не метрику, а корректность
схемы валидации. Модель, подсматривающая будущее, ловится именно здесь.
"""

from __future__ import annotations

import numpy as np
import pytest

from forecasting.backtest import rolling_origin_backtest
from forecasting.baselines import NaiveForecaster, SeasonalNaiveForecaster


def test_fold_count_matches_schedule():
    y = list(range(100))
    res = rolling_origin_backtest(
        NaiveForecaster, y, horizon=3, min_train_size=60, step=1, season_length=12
    )
    # origins: 60, 61, ..., 97 -> 38 фолдов
    assert res.n_folds == 38
    assert all(len(f.y_true) == 3 for f in res.folds)


def test_step_reduces_number_of_folds():
    y = list(range(100))
    dense = rolling_origin_backtest(NaiveForecaster, y, horizon=3, min_train_size=60, step=1)
    sparse = rolling_origin_backtest(NaiveForecaster, y, horizon=3, min_train_size=60, step=6)
    assert sparse.n_folds < dense.n_folds


def test_no_lookahead():
    """Модель обучается строго на префиксе ряда.

    Подсовываем модель, которая запоминает длину поданной обучающей выборки, и
    проверяем, что она ни разу не превысила номер начала координат.
    """
    seen: list[int] = []

    class Spy(NaiveForecaster):
        def fit(self, y):
            seen.append(len(y))
            return super().fit(y)

    y = list(range(80))
    res = rolling_origin_backtest(Spy, y, horizon=4, min_train_size=50, step=1)
    origins = [f.origin for f in res.folds]
    assert seen == origins
    assert max(seen) <= len(y) - 4


def test_seasonal_naive_has_mase_of_one_by_construction():
    """Калибровка шкалы MASE.

    Знаменатель MASE -- ошибка сезонно-наивного прогноза, поэтому у самого
    сезонно-наивного прогноза MASE тождественно равен единице. Это делает
    метрику читаемой: MASE < 1 означает "лучше бенчмарка", MASE > 1 -- хуже.
    Тест страхует от случайной подмены знаменателя при рефакторинге.
    """
    base = np.tile([1.0, 4.0, 2.0, 7.0], 40)
    drift = np.arange(len(base)) * 0.01  # чтобы сезонные разности не были нулевыми
    y = (base + drift).tolist()

    res = rolling_origin_backtest(
        lambda: SeasonalNaiveForecaster(season_length=4),
        y,
        horizon=4,
        min_train_size=40,
        season_length=4,
    )
    assert res.metrics["mase"] == pytest.approx(1.0, rel=1e-6)
    assert res.metrics["mae"] == pytest.approx(0.04, abs=1e-9)


def test_metrics_keys_present():
    y = list(np.sin(np.arange(120) * np.pi / 6) + 1)
    res = rolling_origin_backtest(NaiveForecaster, y, horizon=3, min_train_size=60)
    assert {"mae", "rmse", "smape", "mase"} <= set(res.metrics)


def test_series_too_short_raises():
    with pytest.raises(ValueError, match="слишком короткий"):
        rolling_origin_backtest(NaiveForecaster, list(range(20)), horizon=3, min_train_size=60)


@pytest.mark.parametrize("bad", [{"horizon": 0}, {"step": 0}, {"min_train_size": 1}])
def test_invalid_arguments_rejected(bad):
    kwargs = {"horizon": 3, "min_train_size": 60, "step": 1, **bad}
    with pytest.raises(ValueError):
        rolling_origin_backtest(NaiveForecaster, list(range(200)), **kwargs)


def test_keep_folds_false_saves_memory():
    y = list(range(200))
    res = rolling_origin_backtest(
        NaiveForecaster, y, horizon=3, min_train_size=60, keep_folds=False
    )
    assert res.folds == []
    assert res.n_folds > 0


class _Diverging(NaiveForecaster):
    """Модель, расходящаяся на заданных фолдах: возвращает NaN без исключения."""

    bad_origins: set[int] = set()

    def fit(self, y):
        self._n = len(y)
        return super().fit(y)

    def predict(self, horizon):
        out = super().predict(horizon)
        if self._n in self.bad_origins:
            out = out.astype(float).copy()
            out[0] = np.nan
        return out


def test_nonfinite_forecast_does_not_poison_metrics():
    """Один NaN не должен превращать итоговый MASE в NaN.

    Расходящийся оптимизатор не бросает исключение -- он молча отдаёт NaN.
    Без явной проверки метрика становится NaN, и модель выглядит просто
    «неизмеренной» вместо «нестабильной».
    """
    y = list(np.tile([1.0, 4.0, 2.0, 7.0], 40) + np.arange(160) * 0.01)

    _Diverging.bad_origins = {60, 63, 70}
    res = rolling_origin_backtest(
        _Diverging, y, horizon=3, min_train_size=50, step=1, season_length=4
    )

    assert np.isfinite(res.metrics["mase"]), "NaN протёк в метрику"
    assert res.n_nonfinite == 3
    assert res.n_failed == 0
    assert res.reliability < 1.0


def test_counters_are_zero_on_healthy_model():
    y = list(range(120))
    res = rolling_origin_backtest(NaiveForecaster, y, horizon=3, min_train_size=60)
    assert res.n_failed == 0
    assert res.n_nonfinite == 0
    assert res.reliability == 1.0
    assert res.n_attempted == res.n_folds


def test_failing_model_counted_not_silently_dropped():
    class Broken(NaiveForecaster):
        def fit(self, y):
            if len(y) % 2 == 0:
                raise RuntimeError("не сошлось")
            return super().fit(y)

    y = list(range(120))
    res = rolling_origin_backtest(Broken, y, horizon=3, min_train_size=60, step=1)
    assert res.n_failed > 0
    assert res.reliability < 1.0


def test_all_folds_diverging_raises_with_diagnosis():
    y = list(np.tile([1.0, 4.0, 2.0, 7.0], 20) + np.arange(80) * 0.01)
    _Diverging.bad_origins = set(range(50, 80))

    with pytest.raises(RuntimeError, match="нечисловой прогноз"):
        rolling_origin_backtest(
            _Diverging, y, horizon=3, min_train_size=50, step=1, season_length=4
        )
    _Diverging.bad_origins = set()
