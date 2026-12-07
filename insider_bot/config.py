"""Load config.toml into typed settings. Unknown keys are errors (catches typos)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from insider_bot.backtest import BacktestConfig
from insider_bot.risk import RiskConfig
from insider_bot.signals import MarketFilterConfig, SignalConfig

DEFAULT_PATH = Path("config.toml")


@dataclass
class StrategyConfig:
    hold_days: int = 60
    entry_limit_buffer_pct: float = 0.01
    cancel_unfilled_after_days: int = 1


@dataclass
class AnalystConfig:
    mode: str = "shadow"  # off | shadow | enforce
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    news_search: bool = True
    max_news_searches: int = 3
    min_confidence_to_trade: float = 0.0
    max_calls_per_day: int = 20


@dataclass
class TradingConfig:
    mode: str = "paper"  # dry_run | paper | live
    price_lookback_days: int = 120


@dataclass
class EdgarConfig:
    max_backfill_days: int = 5
    request_delay_seconds: float = 0.15


@dataclass
class BacktestSection:
    starting_cash: float = 100_000
    slippage_bps: float = 10
    commission_per_trade: float = 0.0


@dataclass
class Settings:
    signals: SignalConfig = field(default_factory=SignalConfig)
    filters: MarketFilterConfig = field(default_factory=MarketFilterConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    backtest: BacktestSection = field(default_factory=BacktestSection)
    analyst: AnalystConfig = field(default_factory=AnalystConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    edgar: EdgarConfig = field(default_factory=EdgarConfig)

    def backtest_config(self) -> BacktestConfig:
        return BacktestConfig(
            starting_cash=self.backtest.starting_cash,
            hold_days=self.strategy.hold_days,
            slippage_bps=self.backtest.slippage_bps,
            commission_per_trade=self.backtest.commission_per_trade,
        )


_CHOICES = {
    ("analyst", "mode"): {"off", "shadow", "enforce"},
    ("analyst", "effort"): {"low", "medium", "high", "xhigh", "max"},
    ("trading", "mode"): {"dry_run", "paper", "live"},
}


class ConfigError(ValueError):
    pass


def load_settings(path: Path | str | None = None) -> Settings:
    path = Path(path) if path else DEFAULT_PATH
    s = Settings()
    if not path.exists():
        if path != DEFAULT_PATH:
            raise ConfigError(f"config file not found: {path}")
        return s  # all defaults
    raw = tomllib.loads(path.read_text())
    for section, values in raw.items():
        if not hasattr(s, section):
            raise ConfigError(f"unknown section [{section}] in {path}")
        target = getattr(s, section)
        allowed = {f.name: f for f in fields(target)}
        for key, val in values.items():
            if key not in allowed:
                raise ConfigError(f"unknown key '{key}' in [{section}] of {path}")
            current = getattr(target, key)
            if isinstance(current, bool) and not isinstance(val, bool):
                raise ConfigError(f"[{section}] {key} must be true or false")
            if isinstance(current, (int, float)) and not isinstance(current, bool):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ConfigError(f"[{section}] {key} must be a number")
                val = type(current)(val) if isinstance(current, float) else val
            choices = _CHOICES.get((section, key))
            if choices and val not in choices:
                raise ConfigError(f"[{section}] {key} must be one of {sorted(choices)}")
            setattr(target, key, val)
    _sanity_check(s)
    return s


def _sanity_check(s: Settings) -> None:
    r = s.risk
    checks = [
        (0 < r.max_position_pct <= 0.25, "risk.max_position_pct must be in (0, 0.25]"),
        (r.max_position_dollars > 0, "risk.max_position_dollars must be > 0"),
        (0 < r.stop_loss_pct < 0.5, "risk.stop_loss_pct must be in (0, 0.5)"),
        (0 < r.max_drawdown_kill_pct < 1, "risk.max_drawdown_kill_pct must be in (0, 1)"),
        (r.max_positions >= 1, "risk.max_positions must be >= 1"),
        (s.signals.min_insiders >= 1, "signals.min_insiders must be >= 1"),
        (s.strategy.hold_days >= 1, "strategy.hold_days must be >= 1"),
        (0 <= s.analyst.min_confidence_to_trade <= 1, "analyst.min_confidence_to_trade must be in [0, 1]"),
    ]
    for ok, msg in checks:
        if not ok:
            raise ConfigError(msg)
