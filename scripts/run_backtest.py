"""End-to-end study: cointegration, static OLS baseline, Kalman hedge, back-test.

Run from the repo root:  python -m scripts.run_backtest
Writes results/summary.csv, results/summary.md and figures to results/.

Design (all choices made without looking at the test period):
  * Formation window 2010-01-01..2015-12-31, test window 2016-01-01..end.
  * OLS baseline: hedge ratio, spread mean and std fitted on the formation window.
  * Kalman (fixed): noise parameters by MLE on the formation window.
  * Kalman (walk-forward): noise parameters re-fitted by MLE each January on all
    earlier data.
  * Entry thresholds picked from {1.0, 1.5, 2.0} by formation-window Sharpe; exit at 0.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from src.backtest import backtest_spread, zscore_signals
from src.baseline import engle_granger, ols_spread_zscore
from src.data import load_prices
from src.kalman import fit_noise_params, kalman_hedge, walk_forward_kalman

warnings.filterwarnings("ignore", category=FutureWarning)

Y, X = "MA", "V"
FORMATION_END = "2015-12-31"
TEST_START = "2016-01-01"
ENTRIES = (1.0, 1.5, 2.0)
COST_BPS = 5.0
OUT = Path(__file__).resolve().parents[1] / "results"


def pick_entry(z, hedge, prices) -> float:
    """Entry threshold with the best Sharpe on the formation window."""
    scores = {}
    for e in ENTRIES:
        r = backtest_spread(prices.loc[:FORMATION_END], zscore_signals(z.loc[:FORMATION_END], entry=e),
                            hedge.loc[:FORMATION_END], Y, X, cost_bps=COST_BPS)
        scores[e] = r.stats["sharpe"] if np.isfinite(r.stats["sharpe"]) else -np.inf
    return max(scores, key=scores.get)


def rolling_coint_pvalue(y, x, window=504, step=21) -> pd.Series:
    out = {}
    for end in range(window, len(y) + 1, step):
        ys, xs = y.iloc[end - window:end], x.iloc[end - window:end]
        out[ys.index[-1]] = coint(ys, xs)[1]
    return pd.Series(out, name="coint_p")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    prices = load_prices((Y, X))
    logp = np.log(prices)
    y, x = logp[Y], logp[X]

    # 1. Cointegration -------------------------------------------------------------
    coint_rows = []
    for name, sl in [("formation 2010-15", slice(None, FORMATION_END)),
                     ("test 2016-26", slice(TEST_START, None)),
                     ("full 2010-26", slice(None, None))]:
        c = engle_granger(y[sl], x[sl])
        coint_rows.append({"window": name, "EG t-stat": c.t_stat, "EG p-value": c.p_value,
                           "5% crit": c.crit_values["5%"], "half-life (days)": c.half_life_days})
    coint_tbl = pd.DataFrame(coint_rows)

    # 2. Static OLS baseline --------------------------------------------------------
    z_ols, h_ols, ols_par = ols_spread_zscore(y, x, FORMATION_END)
    e_ols = pick_entry(z_ols, h_ols, prices)

    # 3. Kalman, fixed parameters from the formation window --------------------------
    d, v, _ = fit_noise_params(y.loc[:FORMATION_END], x.loc[:FORMATION_END])
    kf = kalman_hedge(y, x, delta=d, obs_var=v)
    e_kf = pick_entry(kf.zscore, kf.beta, prices)

    # 4. Kalman, walk-forward parameters ---------------------------------------------
    kf_wf, wf_params = walk_forward_kalman(y, x, TEST_START)
    # Formation-window output for threshold choice uses the fixed-parameter run.
    z_wf = pd.concat([kf.zscore.loc[:FORMATION_END], kf_wf["zscore"]])
    b_wf = pd.concat([kf.beta.loc[:FORMATION_END], kf_wf["beta"]])
    e_wf = pick_entry(z_wf, b_wf, prices)

    # 5. Test-period back-tests -------------------------------------------------------
    strategies = {
        "Static OLS hedge": (z_ols, h_ols, e_ols),
        "Kalman (fixed params)": (kf.zscore, kf.beta, e_kf),
        "Kalman (walk-forward)": (z_wf, b_wf, e_wf),
    }
    rows, equity = [], {}
    for name, (z, h, e) in strategies.items():
        for cost in (0.0, COST_BPS, 10.0):
            res = backtest_spread(prices, zscore_signals(z, entry=e), h, Y, X,
                                  cost_bps=cost, start=TEST_START)
            rows.append({"strategy": name, "entry_z": e, "cost_bps": cost, **res.stats})
            if cost == COST_BPS:
                equity[name] = res.equity
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    z_cal = pd.DataFrame({
        "Kalman fixed": kf.zscore.loc[TEST_START:].groupby(lambda t: t.year).std(),
        "Kalman walk-forward": kf_wf["zscore"].groupby(lambda t: t.year).std(),
    })

    # 6. Write-up table ---------------------------------------------------------------
    fmt = summary[summary.cost_bps == COST_BPS].set_index("strategy")[
        ["entry_z", "ann_return", "ann_vol", "sharpe", "max_drawdown", "n_trades", "hit_rate", "time_in_market"]]
    with open(OUT / "summary.md", "w") as f:
        f.write("## Cointegration (Engle-Granger, log prices)\n\n")
        f.write(coint_tbl.to_markdown(index=False, floatfmt=".3f") + "\n\n")
        f.write(f"## Static OLS (formation)\n\nalpha = {ols_par['alpha']:.4f}, beta = {ols_par['beta']:.4f}\n\n")
        f.write(f"## Kalman noise parameters (formation MLE)\n\ndelta = {d:.2e}, V = {v:.2e}\n\n")
        f.write("## Walk-forward parameters\n\n" + wf_params.to_markdown(index=False, floatfmt=".2e") + "\n\n")
        f.write(f"## Test period {TEST_START} onwards, {COST_BPS:.0f} bps costs\n\n")
        f.write(fmt.to_markdown(floatfmt=".3f") + "\n\n")
        f.write("## Cost sensitivity (Sharpe)\n\n")
        f.write(summary.pivot(index="strategy", columns="cost_bps", values="sharpe").to_markdown(floatfmt=".2f") + "\n\n")
        f.write("## Standardised-innovation calibration (std by year, ideal = 1)\n\n")
        f.write(z_cal.to_markdown(floatfmt=".2f") + "\n")

    # 7. Figures ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    logp.plot(ax=ax)
    ax.axvline(pd.Timestamp(TEST_START), color="k", ls="--", lw=1)
    ax.set_title("Log prices (dashed: start of test period)")
    fig.tight_layout(); fig.savefig(OUT / "01_log_prices.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    kf.beta.loc["2011":].plot(ax=ax, label="Kalman beta_t (fixed params)")
    kf_wf["beta"].plot(ax=ax, label="Kalman beta_t (walk-forward)", alpha=0.8)
    ax.axhline(ols_par["beta"], color="k", ls="--", lw=1, label="Static OLS beta (formation)")
    ax.set_title("Hedge ratio of log MA on log V"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "02_hedge_ratio.png", dpi=130); plt.close(fig)

    pv = rolling_coint_pvalue(y, x)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    pv.plot(ax=ax); ax.axhline(0.05, color="r", ls="--", lw=1, label="5%")
    ax.set_title("Rolling 2-year Engle-Granger p-value"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "03_rolling_coint.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, (name, z, e) in zip(axes, [("Static OLS spread z", z_ols, e_ols),
                                       ("Kalman standardised innovation (walk-forward)", z_wf, e_wf)]):
        z.loc[TEST_START:].plot(ax=ax, lw=0.6)
        for s in (e, -e):
            ax.axhline(s, color="r", ls="--", lw=1)
        ax.set_title(f"{name}, entry = ±{e}")
    fig.tight_layout(); fig.savefig(OUT / "04_zscores.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    pd.DataFrame(equity).plot(ax=ax)
    ax.set_title(f"Test-period equity, {COST_BPS:.0f} bps costs, gross exposure 1")
    fig.tight_layout(); fig.savefig(OUT / "05_equity.png", dpi=130); plt.close(fig)

    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
