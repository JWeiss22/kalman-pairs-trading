"""Signal generation and a daily back-test for a two-asset spread."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def zscore_signals(
    z: pd.Series,
    entry: float = 2.0,
    exit: float = 0.0,
    stop: float | None = None,
) -> pd.Series:
    """Mean-reversion position in the spread from a z-score.

    +1 = long spread (long y, short x) when z < -entry; -1 = short spread when
    z > entry; positions close when z crosses back through +/-exit, or (if set)
    when |z| exceeds ``stop``. The position at t is decided with z_t only.
    """
    if entry <= exit:
        raise ValueError("entry must exceed exit")
    pos = np.zeros(len(z))
    cur = 0
    for t, zt in enumerate(z.to_numpy()):
        if np.isnan(zt):
            pos[t] = cur
            continue
        if cur == 0:
            if zt > entry:
                cur = -1
            elif zt < -entry:
                cur = 1
        elif cur == 1 and (zt >= -exit or (stop is not None and zt < -stop)):
            cur = 0
        elif cur == -1 and (zt <= exit or (stop is not None and zt > stop)):
            cur = 0
        pos[t] = cur
    return pd.Series(pos, index=z.index, name="position")


@dataclass
class BacktestResult:
    returns: pd.Series      # daily net strategy returns
    weights: pd.DataFrame   # weights held over day t (decided at close t-1)
    stats: dict

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod().rename("equity")


def backtest_spread(
    prices: pd.DataFrame,
    position: pd.Series,
    hedge_ratio: pd.Series,
    y_col: str,
    x_col: str,
    cost_bps: float = 5.0,
    start: str | None = None,
) -> BacktestResult:
    """Daily back-test of a spread position, gross exposure normalised to 1.

    With log prices, y = alpha + beta * log x means a 1% move in x pairs with a
    beta% move in y, so each $1 long in y is hedged with $beta short in x. Weights
    decided at the close of day t-1 earn the simple returns of day t (no
    look-ahead). Costs of ``cost_bps`` are charged on every unit of turnover,
    including daily rebalancing of the hedge.
    """
    df = pd.concat(
        [prices[[y_col, x_col]], position.rename("pos"), hedge_ratio.rename("beta")],
        axis=1,
        join="inner",
    ).dropna()
    gross = 1.0 + df["beta"].abs()
    w = pd.DataFrame(
        {y_col: df["pos"] / gross, x_col: -df["pos"] * df["beta"] / gross},
        index=df.index,
    )
    rets = df[[y_col, x_col]].pct_change()
    held = w.shift(1)                       # decided yesterday, earns today
    pnl = (held * rets).sum(axis=1, min_count=1)
    turnover = held.diff().abs().sum(axis=1)
    net = (pnl - turnover * cost_bps / 1e4).fillna(0.0)

    if start is not None:
        net = net.loc[start:]
        held = held.loc[start:]
        pos = df["pos"].loc[start:]
    else:
        pos = df["pos"]
    return BacktestResult(returns=net.rename("returns"), weights=held, stats=_stats(net, pos))


def _stats(r: pd.Series, pos: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    ann_ret = (1 + r).prod() ** (TRADING_DAYS / max(len(r), 1)) - 1
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan

    # Round trips: a trade opens when the position becomes non-zero.
    opens = (pos != 0) & (pos.shift(1, fill_value=0) != pos)
    trade_id = opens.cumsum().where(pos != 0)
    trade_pnl = r.groupby(trade_id.shift(1)).sum() if trade_id.notna().any() else pd.Series(dtype=float)
    return {
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(dd.min()),
        "n_trades": int(opens.sum()),
        "hit_rate": float((trade_pnl > 0).mean()) if len(trade_pnl) else np.nan,
        "time_in_market": float((pos != 0).mean()),
    }
