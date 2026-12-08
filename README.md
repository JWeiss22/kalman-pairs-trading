# Kalman-filter pairs trading: Mastercard vs Visa

A pairs-trading study on MA and V (daily, 2010–2026) comparing a **static OLS hedge** with a **Kalman-filter hedge ratio** that drifts over time. The project covers the model derivation, cointegration testing, an out-of-sample back-test with transaction costs, and tests on synthetic data.

## Method

| Step | What | Where |
|---|---|---|
| Model | Hedge ratio and intercept as a random walk in a linear-Gaussian state-space model; Kalman predict and update derived from Gaussian conditioning | [`notes/derivation.md`](notes/derivation.md), [`src/kalman.py`](src/kalman.py) |
| Noise parameters | δ (state drift) and V (spread noise) by maximum likelihood (prediction-error decomposition); fixed on the formation window, or re-fitted each January (walk-forward) | `fit_noise_params`, `walk_forward_kalman` |
| Baseline | Engle–Granger cointegration test; static OLS hedge with spread mean and std fixed on the formation window | [`src/baseline.py`](src/baseline.py) |
| Signal | Mean reversion on the z-score: enter at ±z_entry, exit at 0. Kalman uses the standardised innovation e_t/√S_t | [`src/backtest.py`](src/backtest.py) |
| Back-test | Weights decided at close t earn day t+1 returns; gross exposure 1; costs on all turnover, including daily hedge rebalancing | [`src/backtest.py`](src/backtest.py) |

**Out-of-sample design:** the formation window is 2010–2015 and the test window runs from 2016 onwards. Every parameter (OLS hedge, spread mean and std, δ, V, entry threshold) is chosen without test-period data. Entry thresholds come from {1.0, 1.5, 2.0}, picked by formation-window Sharpe.

## Results (test period 2016 onwards, 5 bps costs)

| Strategy | Entry z | Ann. return | Ann. vol | Sharpe | Max DD | Trades | Hit rate |
|---|---|---|---|---|---|---|---|
| Static OLS hedge | 2.0 | 1.1% | 4.9% | 0.25 | −9.2% | 2 | 100% |
| Kalman (fixed params) | 1.0 | 0.8% | 2.5% | 0.33 | −4.0% | 102 | 72% |
| Kalman (walk-forward) | 1.0 | 0.5% | 3.0% | 0.19 | −5.5% | 155 | 67% |

Sharpe by cost level: Kalman (fixed) 0.72 at 0 bps, 0.33 at 5 bps and −0.06 at 10 bps. The static OLS hedge holds 0.25 throughout because it barely trades. Full output is in [`results/summary.md`](results/summary.md).

![Hedge ratio](results/02_hedge_ratio.png)
![Equity](results/05_equity.png)

## Findings

1. **MA and V are not reliably cointegrated.** Engle–Granger p = 0.37 on 2010–15, 0.10 on 2016–26 and 0.06 on the full sample, with a spread half-life of 2–3 months. The rolling two-year p-value ([`results/03_rolling_coint.png`](results/03_rolling_coint.png)) is below 5% in only 23% of windows.
2. **The hedge ratio is not stable.** The Kalman β drifts from about 0.85 to about 1.0 over the sample, so a hedge fixed in 2015 is stale within a few years. The static OLS spread drifts away from its formation mean and the baseline sits in the same position for most of the test period (76% of days, 2 trades). Its Sharpe comes from a directional drift, not repeated mean reversion.
3. **The Kalman strategy trades as intended but its edge is thin.** It trades often, with short holding periods and a 67–72% hit rate, but the edge is small enough that costs above about 5 bps per unit of turnover remove it. Innovations are close to white noise (lag-1 autocorrelation about 0), so once the filter has absorbed the drift there is little predictable mean reversion left.
4. **Calibration degrades out of sample.** Standardised innovations have std 1.00 on the formation window but 0.4–0.9 in the test period, because the x²·Var(β) term in the predicted variance grows as V's price trends. Walk-forward re-estimation improves this but doesn't remove it (see `notes/derivation.md` §7).

**Conclusion:** adaptive hedging handles the drifting relationship far better than a static hedge. But MA/V is not a strong stand-alone mean-reversion trade after realistic costs.

## Possible extensions

- Fix the calibration drift: model the hedge on demeaned or returns-based regressors, or let V and δ adapt online (e.g. a variance-scaled or EM-updated filter).
- Separate process noise for α and β, estimated by MLE.
- Test on a basket of candidate pairs with a pre-screening step, rather than one pair.

## Run it

```bash
pip install -r requirements.txt
python -m scripts.run_backtest   # downloads prices (cached in data/), writes results/
python -m pytest -q              # 8 tests on synthetic data
```

## Tests

[`tests/test_kalman.py`](tests/test_kalman.py) simulates data from the assumed model and checks:
- the filter tracks a drifting β with under half the error of static OLS;
- standardised innovations are N(0,1) and white under the true parameters;
- it recovers a constant β;
- MLE recovers the noise scale;
- there is no look-ahead in the filter or back-test;
- Engle–Granger separates cointegrated from independent series.
