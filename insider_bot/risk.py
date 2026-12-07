"""Hard risk limits. Shared by the backtest now and the live trader later.

Nothing upstream (signals, the Claude analyst) can override these: the
analyst may only *veto* or *shrink* a trade, never enlarge it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class RiskConfig:
    max_position_pct: float = 0.05  # of equity, per position
    max_position_dollars: float = 5_000  # absolute cap per position
    max_positions: int = 15
    max_new_positions_per_day: int = 3
    stop_loss_pct: float = 0.10  # exit if price falls 10% below entry
    daily_loss_halt_pct: float = 0.02  # no new entries the day after a -2% day
    max_drawdown_kill_pct: float = 0.15  # flatten everything & stop trading


@dataclass
class RiskManager:
    cfg: RiskConfig
    peak_equity: float = 0.0
    prev_equity: float | None = None
    halted_until_next_day: bool = False
    killed: bool = False
    events: list[dict] = field(default_factory=list)

    def can_open(self, n_open: int) -> tuple[bool, str]:
        if self.killed:
            return False, "kill_switch"
        if self.halted_until_next_day:
            return False, "daily_loss_halt"
        if n_open >= self.cfg.max_positions:
            return False, "max_positions"
        return True, ""

    def position_dollars(self, equity: float, cash: float, scale: float = 1.0) -> float:
        """Size for a new position. ``scale`` in [0, 1] lets the analyst shrink it."""
        scale = min(max(scale, 0.0), 1.0)
        target = min(equity * self.cfg.max_position_pct, self.cfg.max_position_dollars)
        return max(0.0, min(target * scale, cash))

    def stop_price(self, entry_price: float) -> float:
        return entry_price * (1 - self.cfg.stop_loss_pct)

    def end_of_day(self, date: pd.Timestamp, equity: float) -> bool:
        """Update state after the close. Returns True if the kill switch just fired."""
        self.halted_until_next_day = False
        if self.prev_equity:
            day_ret = equity / self.prev_equity - 1
            if day_ret <= -self.cfg.daily_loss_halt_pct:
                self.halted_until_next_day = True
                self.events.append({"date": date, "event": "daily_loss_halt", "value": day_ret})
        self.prev_equity = equity
        self.peak_equity = max(self.peak_equity, equity)
        dd = equity / self.peak_equity - 1 if self.peak_equity else 0.0
        if not self.killed and dd <= -self.cfg.max_drawdown_kill_pct:
            self.killed = True
            self.events.append({"date": date, "event": "kill_switch", "value": dd})
            return True
        return False
