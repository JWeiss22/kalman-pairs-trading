"""Kalman filter for a time-varying hedge ratio.

State-space model (see notes/derivation.md):

    state:        theta_t = theta_{t-1} + w_t,     w_t ~ N(0, W)
    observation:  y_t     = H_t theta_t + v_t,     v_t ~ N(0, V)

with theta_t = [alpha_t, beta_t]^T, H_t = [1, x_t], and W = delta / (1 - delta) * I.
Here y_t and x_t are log prices of the two assets, so beta_t is the hedge ratio
and alpha_t the time-varying intercept of the spread.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class KalmanResult:
    """Output of :func:`kalman_hedge`, one row per observation."""

    alpha: pd.Series          # filtered intercept  E[alpha_t | y_1..t]
    beta: pd.Series           # filtered hedge ratio E[beta_t | y_1..t]
    beta_prior: pd.Series     # one-step-ahead hedge ratio E[beta_t | y_1..t-1]
    innovation: pd.Series     # e_t = y_t - H_t theta_{t|t-1}
    innovation_var: pd.Series  # S_t = H_t P_{t|t-1} H_t^T + V
    zscore: pd.Series         # e_t / sqrt(S_t): standardised innovation
    loglik: float             # Gaussian log-likelihood sum_t log N(e_t; 0, S_t)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "alpha": self.alpha,
                "beta": self.beta,
                "beta_prior": self.beta_prior,
                "innovation": self.innovation,
                "innovation_var": self.innovation_var,
                "zscore": self.zscore,
            }
        )


def kalman_hedge(
    y: pd.Series,
    x: pd.Series,
    delta: float = 1e-5,
    obs_var: float = 1e-3,
    theta0: np.ndarray | None = None,
    P0: np.ndarray | None = None,
    burn_in: int = 0,
) -> KalmanResult:
    """Run the Kalman filter for y_t = alpha_t + beta_t * x_t + v_t.

    Parameters
    ----------
    y, x : aligned series (typically log prices).
    delta : process-noise parameter; W = delta / (1 - delta) * I. Larger delta lets
        the hedge ratio move faster.
    obs_var : observation-noise variance V.
    theta0, P0 : prior mean and covariance of the initial state. Defaults to a
        zero mean with a large (diffuse) covariance.
    burn_in : number of initial observations excluded from the log-likelihood,
        while the diffuse prior is still being dominated by data.

    Returns
    -------
    KalmanResult. Every quantity at time t uses data up to and including t only,
    except ``beta_prior`` and ``innovation``/``zscore``, which use the prediction
    made with data up to t-1: there is no look-ahead.
    """
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if obs_var <= 0:
        raise ValueError("obs_var must be positive")

    y, x = y.align(x, join="inner")
    yv = y.to_numpy(dtype=float)
    xv = x.to_numpy(dtype=float)
    n = len(yv)

    W = delta / (1.0 - delta) * np.eye(2)
    V = float(obs_var)
    theta = np.zeros(2) if theta0 is None else np.asarray(theta0, dtype=float).copy()
    P = np.eye(2) * 1e2 if P0 is None else np.asarray(P0, dtype=float).copy()

    alpha = np.empty(n)
    beta = np.empty(n)
    beta_prior = np.empty(n)
    e = np.empty(n)
    S = np.empty(n)
    loglik = 0.0

    for t in range(n):
        # Predict: random-walk state, so the mean carries over and uncertainty grows.
        theta_pred = theta
        P_pred = P + W

        H = np.array([1.0, xv[t]])
        y_hat = H @ theta_pred
        e_t = yv[t] - y_hat                 # innovation
        S_t = H @ P_pred @ H + V            # innovation variance (scalar)
        K = P_pred @ H / S_t                # Kalman gain (2,)

        # Update: move the state toward the observation in proportion to the gain.
        theta = theta_pred + K * e_t
        # Joseph form keeps P symmetric positive semi-definite numerically.
        I_KH = np.eye(2) - np.outer(K, H)
        P = I_KH @ P_pred @ I_KH.T + V * np.outer(K, K)

        alpha[t], beta[t] = theta
        beta_prior[t] = theta_pred[1]
        e[t] = e_t
        S[t] = S_t
        if t >= burn_in:
            loglik += -0.5 * (np.log(2 * np.pi * S_t) + e_t**2 / S_t)

    idx = y.index
    return KalmanResult(
        alpha=pd.Series(alpha, idx, name="alpha"),
        beta=pd.Series(beta, idx, name="beta"),
        beta_prior=pd.Series(beta_prior, idx, name="beta_prior"),
        innovation=pd.Series(e, idx, name="innovation"),
        innovation_var=pd.Series(S, idx, name="innovation_var"),
        zscore=pd.Series(e / np.sqrt(S), idx, name="zscore"),
        loglik=float(loglik),
    )


def fit_noise_params(
    y: pd.Series,
    x: pd.Series,
    burn_in: int = 20,
    x0: tuple[float, float] = (1e-5, 1e-4),
) -> tuple[float, float, float]:
    """Choose (delta, obs_var) by maximum likelihood.

    Maximises the prediction-error log-likelihood over log(delta) and log(obs_var)
    with Nelder-Mead, which keeps both parameters positive without bounds.

    Use this on the formation (training) window only, then run the filter with the
    chosen values on the full sample, so that test-period performance is out of
    sample with respect to the noise parameters.

    Returns (delta, obs_var, max log-likelihood).
    """
    from scipy.optimize import minimize

    def neg_ll(params):
        d, v = np.exp(params)
        if d >= 1:
            return np.inf
        return -kalman_hedge(y, x, delta=d, obs_var=v, burn_in=burn_in).loglik

    res = minimize(neg_ll, np.log(x0), method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 400})
    d, v = np.exp(res.x)
    return float(d), float(v), float(-res.fun)


def walk_forward_kalman(
    y: pd.Series,
    x: pd.Series,
    test_start: str,
    refit: str = "YS",
    burn_in: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kalman filter with noise parameters re-estimated out of sample.

    At the start of each refit period (default: each calendar year) from
    ``test_start`` on, (delta, obs_var) are fitted by maximum likelihood on all data
    before that date, and the filter is run over the history up to the end of the
    period with those values. Only that period's output is kept, so every output
    uses parameters estimated strictly from earlier data.

    Returns (filter output from test_start on, table of fitted parameters).
    """
    y, x = y.align(x, join="inner")
    starts = pd.date_range(test_start, y.index[-1], freq=refit)
    if len(starts) == 0 or starts[0] > pd.Timestamp(test_start):
        starts = starts.insert(0, pd.Timestamp(test_start))
    bounds = list(starts) + [y.index[-1] + pd.Timedelta(days=1)]

    parts, params = [], []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        train_y, train_x = y[y.index < lo], x[x.index < lo]
        d, v, ll = fit_noise_params(train_y, train_x, burn_in=burn_in)
        hist = y.index < hi
        out = kalman_hedge(y[hist], x[hist], delta=d, obs_var=v).to_frame()
        parts.append(out[out.index >= lo])
        params.append({"period_start": lo, "delta": d, "obs_var": v, "train_loglik": ll})
    return pd.concat(parts), pd.DataFrame(params)
