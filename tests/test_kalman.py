"""Tests on synthetic data where the true hedge ratio is known."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import backtest_spread, zscore_signals
from src.baseline import engle_granger, ols_hedge
from src.kalman import fit_noise_params, kalman_hedge


def make_pair(n=1500, delta=1e-5, obs_var=1e-4, seed=0, beta0=1.0, alpha0=0.2):
    """Simulate exactly the model the filter assumes: random-walk alpha_t, beta_t."""
    rng = np.random.default_rng(seed)
    q = delta / (1 - delta)
    alpha = alpha0 + np.cumsum(rng.normal(0, np.sqrt(q), n))
    beta = beta0 + np.cumsum(rng.normal(0, np.sqrt(q), n))
    x = 4.0 + np.cumsum(rng.normal(0, 0.01, n))      # log-price-like regressor
    y = alpha + beta * x + rng.normal(0, np.sqrt(obs_var), n)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.Series(y, idx), pd.Series(x, idx), pd.Series(beta, idx)


def test_tracks_time_varying_beta_better_than_static_ols():
    y, x, beta = make_pair(delta=1e-4, seed=1)
    kf = kalman_hedge(y, x, delta=1e-4, obs_var=1e-4)
    _, b_ols = ols_hedge(y, x)
    burn = 200
    rmse_kf = np.sqrt(((kf.beta - beta).iloc[burn:] ** 2).mean())
    rmse_ols = np.sqrt(((b_ols - beta).iloc[burn:] ** 2).mean())
    assert rmse_kf < 0.5 * rmse_ols


def test_standardised_innovations_are_standard_normal_under_true_params():
    y, x, _ = make_pair(delta=1e-5, obs_var=1e-4, seed=2, n=3000)
    z = kalman_hedge(y, x, delta=1e-5, obs_var=1e-4).zscore.iloc[100:]
    assert abs(z.mean()) < 0.1
    assert z.std() == pytest.approx(1.0, abs=0.1)
    assert abs(z.autocorr(1)) < 0.1          # innovations should be white


def test_recovers_constant_beta():
    rng = np.random.default_rng(3)
    n = 2000
    x = pd.Series(4.0 + np.cumsum(rng.normal(0, 0.01, n)))
    y = 0.3 + 1.5 * x + rng.normal(0, 0.01, n)
    kf = kalman_hedge(y, x, delta=1e-9, obs_var=1e-4)
    assert kf.beta.iloc[-1] == pytest.approx(1.5, abs=0.05)


def test_no_look_ahead():
    y, x, _ = make_pair(seed=4)
    base = kalman_hedge(y, x).to_frame()
    y2 = y.copy()
    y2.iloc[1000:] += 5.0                     # change the future only
    shocked = kalman_hedge(y2, x).to_frame()
    pd.testing.assert_frame_equal(base.iloc[:1000], shocked.iloc[:1000])


def test_mle_recovers_noise_scale():
    y, x, _ = make_pair(delta=1e-5, obs_var=1e-4, seed=5, n=2500)
    d, v, _ = fit_noise_params(y, x)
    assert 1e-6 < d < 1e-4                    # within an order of magnitude
    assert 3e-5 < v < 3e-4


def test_engle_granger_separates_cointegrated_from_independent():
    rng = np.random.default_rng(6)
    n = 1500
    x = pd.Series(np.cumsum(rng.normal(0, 0.01, n)))
    spread = np.zeros(n)
    for t in range(1, n):                     # AR(1) spread, half-life ~ 14 days
        spread[t] = 0.95 * spread[t - 1] + rng.normal(0, 0.005)
    y_coint = 0.1 + 0.8 * x + spread
    y_indep = pd.Series(np.cumsum(rng.normal(0, 0.01, n)))
    assert engle_granger(y_coint, x).p_value < 0.01
    assert engle_granger(y_indep, x).p_value > 0.05
    assert engle_granger(y_coint, x).half_life_days == pytest.approx(np.log(2) / 0.05, rel=0.5)


def test_zscore_signals_state_machine():
    z = pd.Series([0, 2.5, 1.0, -0.1, 0, -2.5, -1.0, 0.2, 0])
    pos = zscore_signals(z, entry=2.0, exit=0.0).tolist()
    assert pos == [0, -1, -1, 0, 0, 1, 1, 0, 0]


def test_backtest_uses_previous_day_weights():
    idx = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"Y": [100, 110, 110, 121], "X": [100, 100, 100, 100]}, index=idx)
    pos = pd.Series([1, 1, 0, 0], index=idx)
    hedge = pd.Series(0.0, index=idx)         # unhedged: all exposure in Y
    res = backtest_spread(prices, pos, hedge, "Y", "X", cost_bps=0)
    # Day 1: held position from day 0 earns +10%. Day 3: flat since day 2, so the
    # +10% move is not earned, which it would be with look-ahead.
    assert res.returns.iloc[1] == pytest.approx(0.10)
    assert res.returns.iloc[3] == pytest.approx(0.0)
