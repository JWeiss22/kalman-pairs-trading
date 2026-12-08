"""Cointegration test and the static OLS hedge baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


@dataclass
class CointResult:
    t_stat: float
    p_value: float
    crit_values: dict          # 1%, 5%, 10% critical values
    adf_spread_p: float        # ADF p-value on the OLS residual spread
    half_life_days: float      # mean-reversion half-life of the spread (AR(1) fit)

    def is_cointegrated(self, level: float = 0.05) -> bool:
        return self.p_value < level


def half_life(spread: pd.Series) -> float:
    """Half-life of mean reversion from Delta s_t = lambda * s_{t-1} + c + eps.

    half-life = -ln 2 / lambda; infinite if lambda >= 0 (no mean reversion).
    """
    s = spread.dropna()
    ds = s.diff().dropna()
    lag = s.shift(1).loc[ds.index]
    lam = sm.OLS(ds, sm.add_constant(lag)).fit().params.iloc[1]
    return float(-np.log(2) / lam) if lam < 0 else float("inf")


def engle_granger(y: pd.Series, x: pd.Series) -> CointResult:
    """Engle-Granger two-step cointegration test of y on x."""
    y, x = y.align(x, join="inner")
    t_stat, p_value, crit = coint(y, x)
    alpha, beta = ols_hedge(y, x)
    spread = y - alpha - beta * x
    return CointResult(
        t_stat=float(t_stat),
        p_value=float(p_value),
        crit_values=dict(zip(("1%", "5%", "10%"), map(float, crit))),
        adf_spread_p=float(adfuller(spread, autolag="AIC", result_object=False)[1]),
        half_life_days=half_life(spread),
    )


def ols_hedge(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """Static hedge: OLS fit of y_t = alpha + beta * x_t. Returns (alpha, beta)."""
    y, x = y.align(x, join="inner")
    params = sm.OLS(y, sm.add_constant(x)).fit().params
    return float(params.iloc[0]), float(params.iloc[1])


def ols_spread_zscore(
    y: pd.Series,
    x: pd.Series,
    formation_end: str,
) -> tuple[pd.Series, pd.Series, dict]:
    """Static-OLS spread z-score with every parameter fixed on the formation window.

    The hedge ratio, spread mean and spread std all come from data up to
    ``formation_end``, so the z-score in the test period is out of sample.
    Returns (zscore, hedge_ratio_series, params).
    """
    y, x = y.align(x, join="inner")
    fy, fx = y.loc[:formation_end], x.loc[:formation_end]
    alpha, beta = ols_hedge(fy, fx)
    spread = y - alpha - beta * x
    form_spread = spread.loc[:formation_end]
    mu, sd = float(form_spread.mean()), float(form_spread.std())
    z = ((spread - mu) / sd).rename("zscore")
    hedge = pd.Series(beta, index=y.index, name="beta")
    return z, hedge, {"alpha": alpha, "beta": beta, "spread_mean": mu, "spread_std": sd}
