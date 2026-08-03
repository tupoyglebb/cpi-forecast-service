from __future__ import annotations

import numpy as np
import pytest

from forecasting.sarimax import SarimaxForecaster, SarimaxOrder


def test_order_exposes_statsmodels_tuples():
    o = SarimaxOrder(p=2, d=1, q=0, P=1, D=1, Q=1, m=12)
    assert o.order == (2, 1, 0)
    assert o.seasonal_order == (1, 1, 1, 12)


@pytest.mark.parametrize("bad", [{"p": -1}, {"d": -1}, {"m": 0}])
def test_invalid_order_rejected(bad):
    with pytest.raises(ValueError):
        SarimaxOrder(**bad)


def test_fit_predict_shapes(seasonal_series):
    model = SarimaxForecaster(SarimaxOrder(p=1, d=0, q=0, P=1, D=0, Q=0, m=12)).fit(seasonal_series)
    out = model.predict(6)
    assert out.point.shape == (6,)
    assert out.lower.shape == out.upper.shape == (6,)


def test_intervals_contain_point_forecast(seasonal_series):
    model = SarimaxForecaster(SarimaxOrder(p=1, d=0, q=0, P=1, D=0, Q=0, m=12)).fit(seasonal_series)
    out = model.predict(6)
    assert np.all(out.lower <= out.point)
    assert np.all(out.point <= out.upper)


def test_wider_interval_for_smaller_alpha(seasonal_series):
    model = SarimaxForecaster(SarimaxOrder(p=1, d=0, q=0, P=1, D=0, Q=0, m=12)).fit(seasonal_series)
    narrow = model.predict(4, alpha=0.20)
    wide = model.predict(4, alpha=0.01)
    assert np.all((wide.upper - wide.lower) > (narrow.upper - narrow.lower))


def test_uncertainty_grows_with_horizon(seasonal_series):
    model = SarimaxForecaster(SarimaxOrder(p=1, d=1, q=0, P=0, D=0, Q=0, m=12)).fit(seasonal_series)
    out = model.predict(12)
    width = out.upper - out.lower
    assert width[-1] > width[0]


def test_diagnostics_reported(seasonal_series):
    model = SarimaxForecaster(SarimaxOrder(p=1, d=0, q=0, P=1, D=0, Q=0, m=12)).fit(seasonal_series)
    d = model.diagnostics()
    assert {"aic", "bic", "ljung_box_pvalue", "n_obs"} <= set(d)
    assert 0 <= d["ljung_box_pvalue"] <= 1
    assert d["n_obs"] == len(seasonal_series)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="не обучена"):
        SarimaxForecaster().predict(3)


def test_short_series_rejected(short_series):
    with pytest.raises(ValueError, match="минимум"):
        SarimaxForecaster().fit(short_series)


def test_nan_rejected(seasonal_series):
    bad = list(seasonal_series)
    bad[10] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        SarimaxForecaster().fit(bad)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
def test_invalid_alpha_rejected(seasonal_series, alpha):
    model = SarimaxForecaster(SarimaxOrder(p=1, d=0, q=0, P=0, D=0, Q=0, m=12)).fit(seasonal_series)
    with pytest.raises(ValueError, match="alpha"):
        model.predict(3, alpha=alpha)


def test_convergence_status_reported(seasonal_series):
    """Статус сходимости оптимизатора попадает в диагностику, а не в stderr."""
    model = SarimaxForecaster(SarimaxOrder(p=1, d=0, q=0, P=1, D=0, Q=0, m=12)).fit(seasonal_series)
    assert model.diagnostics()["converged"] in (0.0, 1.0)


def test_no_convergence_warning_leaks_to_caller(seasonal_series, recwarn):
    """Предупреждения statsmodels перехвачены и не всплывают у вызывающего кода."""
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    SarimaxForecaster(SarimaxOrder(p=2, d=0, q=2, P=1, D=1, Q=1, m=12)).fit(seasonal_series)
    assert not [w for w in recwarn if issubclass(w.category, ConvergenceWarning)]


def test_residuals_public_accessor(seasonal_series):
    model = SarimaxForecaster(SarimaxOrder(p=1, d=0, q=0, P=1, D=0, Q=0, m=12)).fit(seasonal_series)
    resid = model.residuals()
    assert resid.shape == (len(seasonal_series),)
    assert np.isfinite(resid).all()


def test_residuals_before_fit_raises():
    with pytest.raises(RuntimeError, match="не обучена"):
        SarimaxForecaster().residuals()
