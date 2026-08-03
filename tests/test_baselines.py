from __future__ import annotations

import numpy as np
import pytest

from forecasting.baselines import MeanForecaster, NaiveForecaster, SeasonalNaiveForecaster


def test_naive_repeats_last_value():
    f = NaiveForecaster().fit([1.0, 2.0, 7.5])
    assert list(f.predict(3)) == [7.5, 7.5, 7.5]


def test_mean_returns_series_mean():
    f = MeanForecaster().fit([1.0, 2.0, 3.0])
    assert f.predict(2) == pytest.approx([2.0, 2.0])


def test_seasonal_naive_repeats_last_full_season():
    y = list(range(24))
    f = SeasonalNaiveForecaster(season_length=12).fit(y)
    # последний сезон -- значения 12..23
    assert list(f.predict(12)) == list(range(12, 24))


def test_seasonal_naive_wraps_beyond_one_season():
    y = list(range(24))
    f = SeasonalNaiveForecaster(season_length=12).fit(y)
    out = f.predict(15)
    assert list(out[:12]) == list(range(12, 24))
    assert list(out[12:]) == [12.0, 13.0, 14.0]


def test_seasonal_naive_is_exact_on_perfectly_periodic_series():
    y = list(np.tile([1.0, 4.0, 2.0], 20))
    f = SeasonalNaiveForecaster(season_length=3).fit(y)
    assert f.predict(6) == pytest.approx([1.0, 4.0, 2.0] * 2)


def test_seasonal_naive_requires_full_season():
    with pytest.raises(ValueError, match="минимум 12"):
        SeasonalNaiveForecaster(season_length=12).fit([1.0] * 5)


@pytest.mark.parametrize(
    "model", [NaiveForecaster(), MeanForecaster(), SeasonalNaiveForecaster(season_length=2)]
)
def test_horizon_must_be_positive(model):
    model.fit([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="horizon"):
        model.predict(0)


def test_empty_series_rejected():
    with pytest.raises(ValueError, match="empty series"):
        NaiveForecaster().fit([])
