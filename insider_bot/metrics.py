"""Performance statistics for an equity curve and its trades."""

from __future__ import annotations

import math

import pandas as pd

TRADING_DAYS = 252


def summarize(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    equity = equity.dropna()
    if len(equity) < 2:
        return {"days": len(equity)}
    rets = equity.pct_change().dropna()
    years = len(equity) / TRADING_DAYS
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else float("nan")
    vol = rets.std() * math.sqrt(TRADING_DAYS)
    sharpe = rets.mean() / rets.std() * math.sqrt(TRADING_DAYS) if rets.std() > 0 else float("nan")
    dd = (equity / equity.cummax() - 1).min()
    out = {
        "start": equity.index[0].date().isoformat(),
        "end": equity.index[-1].date().isoformat(),
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": dd,
    }
    if trades is not None and not trades.empty:
        out.update(
            {
                "trades": len(trades),
                "win_rate": float((trades["return"] > 0).mean()),
                "avg_trade_return": float(trades["return"].mean()),
                "median_trade_return": float(trades["return"].median()),
                "avg_days_held": float(trades["days_held"].mean()),
            }
        )
    else:
        out["trades"] = 0
    return out


def buy_and_hold(px: pd.DataFrame, calendar: pd.DatetimeIndex, cash: float) -> pd.Series:
    """Benchmark: buy at the first day's open, hold to the end."""
    closes = px["close"].reindex(calendar).ffill()
    first_open = float(px["open"].reindex(calendar).dropna().iloc[0])
    return (closes / first_open * cash).rename("benchmark")


def format_report(name: str, stats: dict) -> str:
    pct = {"total_return", "cagr", "volatility", "max_drawdown", "win_rate",
           "avg_trade_return", "median_trade_return"}
    lines = [f"== {name} =="]
    for k, v in stats.items():
        if isinstance(v, float):
            v = f"{v:+.2%}" if k in pct else f"{v:.2f}"
        lines.append(f"  {k:<20} {v}")
    return "\n".join(lines)
