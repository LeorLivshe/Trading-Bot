"""Daily-bar, event-driven backtest.

Rules (all conservative on purpose):
- Enter at the OPEN of the first trading day strictly after the signal date.
- Pay ``slippage_bps`` on every fill (both sides).
- Exit when the day's LOW touches the stop (filled at the stop, or at the open
  if it gapped through), or at the CLOSE after ``hold_days`` trading days.
- The RiskManager can block entries (daily-loss halt, max positions) and
  flatten everything (drawdown kill switch).
- Positions whose price data ends (delisting, ticker change) are closed at
  the last known close.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from insider_bot.risk import RiskConfig, RiskManager


@dataclass
class BacktestConfig:
    starting_cash: float = 100_000
    hold_days: int = 60  # trading days
    slippage_bps: float = 10  # per side
    commission_per_trade: float = 0.0  # Alpaca stock trades are commission-free


@dataclass
class _Position:
    ticker: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    stop: float
    days_held: int = 0
    last_price: float = 0.0


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    risk_events: pd.DataFrame
    skipped: pd.DataFrame = field(default_factory=pd.DataFrame)


def run_backtest(
    signals: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    calendar: pd.DatetimeIndex,
    cfg: BacktestConfig,
    risk_cfg: RiskConfig,
) -> BacktestResult:
    """``signals`` needs columns ticker, signal_date (and optionally total_value).

    ``calendar`` is the list of trading days to simulate (e.g. SPY's index
    sliced to the test period).
    """
    calendar = pd.DatetimeIndex(calendar).sort_values()
    slip = cfg.slippage_bps / 10_000
    risk = RiskManager(risk_cfg)

    # Map each signal to its entry day: first trading day after the signal date.
    entries: dict[pd.Timestamp, list] = {}
    sig = signals.sort_values(
        ["signal_date"] + (["total_value"] if "total_value" in signals else []),
        ascending=[True] + ([False] if "total_value" in signals else []),
    )
    for row in sig.itertuples(index=False):
        pos = calendar.searchsorted(row.signal_date, side="right")
        if pos < len(calendar):
            entries.setdefault(calendar[pos], []).append(row)

    cash = cfg.starting_cash
    equity_prev = cfg.starting_cash
    positions: dict[str, _Position] = {}
    trades, skipped, curve = [], [], []

    def close_position(p: _Position, date, price, reason):
        nonlocal cash
        proceeds = p.shares * price - cfg.commission_per_trade
        cash += proceeds
        cost = p.shares * p.entry_price + cfg.commission_per_trade
        trades.append(
            {
                "ticker": p.ticker,
                "signal_date": p.signal_date,
                "entry_date": p.entry_date,
                "entry_price": p.entry_price,
                "exit_date": date,
                "exit_price": price,
                "shares": p.shares,
                "pnl": proceeds - cost,
                "return": proceeds / cost - 1,
                "days_held": p.days_held,
                "exit_reason": reason,
            }
        )

    for day in calendar:
        # ---- entries at the open --------------------------------------- #
        opened_today = 0
        for row in entries.get(day, []):
            ok, why = risk.can_open(len(positions))
            if ok and opened_today >= risk_cfg.max_new_positions_per_day:
                ok, why = False, "max_new_positions_per_day"
            px = prices.get(row.ticker)
            if ok and row.ticker in positions:
                ok, why = False, "already_held"
            if ok and (px is None or day not in px.index):
                ok, why = False, "no_bar_on_entry_day"
            if not ok:
                skipped.append({"ticker": row.ticker, "date": day, "reason": why})
                continue
            fill = float(px.at[day, "open"]) * (1 + slip)
            dollars = risk.position_dollars(equity_prev, cash)
            shares = math.floor(dollars / fill) if fill > 0 else 0
            if shares < 1:
                skipped.append({"ticker": row.ticker, "date": day, "reason": "no_cash"})
                continue
            cash -= shares * fill + cfg.commission_per_trade
            positions[row.ticker] = _Position(
                ticker=row.ticker,
                signal_date=row.signal_date,
                entry_date=day,
                entry_price=fill,
                shares=shares,
                stop=risk.stop_price(fill),
                last_price=fill,
            )
            opened_today += 1

        # ---- exits during / at the close ------------------------------- #
        for t in list(positions):
            p = positions[t]
            px = prices[t]
            if day not in px.index:
                if day > px.index[-1]:  # data ended: delisted / renamed
                    close_position(p, day, p.last_price * (1 - slip), "data_end")
                    del positions[t]
                continue
            bar = px.loc[day]
            p.days_held += 1
            p.last_price = float(bar["close"])
            if float(bar["low"]) <= p.stop:
                fill = min(float(bar["open"]), p.stop) * (1 - slip)
                close_position(p, day, fill, "stop_loss")
                del positions[t]
            elif p.days_held >= cfg.hold_days:
                close_position(p, day, p.last_price * (1 - slip), "time_exit")
                del positions[t]

        # ---- mark to market & risk checks ------------------------------ #
        equity = cash + sum(p.shares * p.last_price for p in positions.values())
        if risk.end_of_day(day, equity):
            for t in list(positions):
                p = positions.pop(t)
                close_position(p, day, p.last_price * (1 - slip), "kill_switch")
            equity = cash
        curve.append((day, equity))
        equity_prev = equity

    # ---- close anything still open at the end -------------------------- #
    if calendar.size:
        for t in list(positions):
            p = positions.pop(t)
            close_position(p, calendar[-1], p.last_price * (1 - slip), "end_of_test")

    return BacktestResult(
        equity=pd.Series(dict(curve), name="equity", dtype=float),
        trades=pd.DataFrame(trades),
        risk_events=pd.DataFrame(risk.events),
        skipped=pd.DataFrame(skipped),
    )
