"""Broker layer: Alpaca (paper or live) and a dry-run stand-in.

Live trading needs ALL of:
  - config.toml  [trading] mode = "live"
  - env ALPACA_LIVE_CONFIRM=I-ACCEPT-THE-RISK
  - env ALPACA_LIVE_API_KEY / ALPACA_LIVE_SECRET_KEY (separate from paper keys)
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

LIVE_CONFIRM_PHRASE = "I-ACCEPT-THE-RISK"


@dataclass
class Account:
    equity: float
    cash: float
    last_equity: float
    trading_blocked: bool = False


@dataclass
class Position:
    symbol: str
    qty: float
    avg_entry_price: float
    current_price: float


@dataclass
class OpenOrder:
    id: str
    symbol: str
    side: str
    created_at: str  # ISO timestamp


class BrokerError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
class AlpacaBroker:
    def __init__(self, api_key: str, secret_key: str, paper: bool):
        from alpaca.trading.client import TradingClient

        self.paper = paper
        self.client = TradingClient(api_key, secret_key, paper=paper)

    def account(self) -> Account:
        a = self.client.get_account()
        return Account(
            equity=float(a.equity), cash=float(a.cash),
            last_equity=float(a.last_equity or a.equity),
            trading_blocked=bool(a.trading_blocked or a.account_blocked),
        )

    def positions(self) -> dict[str, Position]:
        return {
            p.symbol: Position(p.symbol, float(p.qty), float(p.avg_entry_price),
                               float(p.current_price or p.avg_entry_price))
            for p in self.client.get_all_positions()
        }

    def open_orders(self, symbol: str | None = None) -> list[OpenOrder]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol] if symbol else None)
        return [
            OpenOrder(str(o.id), o.symbol, str(getattr(o.side, "value", o.side)), o.created_at.isoformat())
            for o in self.client.get_orders(filter=req)
        ]

    def buy_with_stop(self, symbol: str, qty: int, limit_price: float, stop_price: float) -> str:
        """Limit buy + attached GTC stop-loss (Alpaca 'OTO' order)."""
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, StopLossRequest

        order = self.client.submit_order(LimitOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.BUY,
            time_in_force=TimeInForce.GTC, limit_price=round(limit_price, 2),
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=round(stop_price, 2)),
            client_order_id=f"ib-{symbol}-{uuid.uuid4().hex[:10]}",
        ))
        return str(order.id)

    def cancel(self, order_id: str) -> None:
        self.client.cancel_order_by_id(order_id)

    def close(self, symbol: str) -> None:
        """Cancel the symbol's open orders (incl. its stop), then sell at market."""
        for o in self.open_orders(symbol):
            self.cancel(o.id)
        self.client.close_position(symbol)

    def close_all(self) -> None:
        self.client.close_all_positions(cancel_orders=True)


# --------------------------------------------------------------------------- #
@dataclass
class DryRunBroker:
    """Sends nothing. A flat account with fixed cash, so the pipeline can run end to end."""
    starting_cash: float = 100_000
    orders: list[dict] = field(default_factory=list)
    paper: bool = True

    def account(self) -> Account:
        return Account(self.starting_cash, self.starting_cash, self.starting_cash)

    def positions(self) -> dict[str, Position]:
        return {}

    def open_orders(self, symbol=None) -> list[OpenOrder]:
        return []

    def buy_with_stop(self, symbol, qty, limit_price, stop_price) -> str:
        oid = f"dry-{uuid.uuid4().hex[:8]}"
        self.orders.append({"id": oid, "symbol": symbol, "qty": qty,
                            "limit": limit_price, "stop": stop_price})
        log.info("[dry run] BUY %s x%d limit %.2f stop %.2f", symbol, qty, limit_price, stop_price)
        return oid

    def cancel(self, order_id):
        log.info("[dry run] cancel %s", order_id)

    def close(self, symbol):
        log.info("[dry run] close %s", symbol)

    def close_all(self):
        log.info("[dry run] close all")


def make_broker(mode: str, starting_cash: float = 100_000, env=os.environ):
    if mode == "dry_run":
        return DryRunBroker(starting_cash)
    if mode == "paper":
        key, secret = env.get("ALPACA_API_KEY", ""), env.get("ALPACA_SECRET_KEY", "")
        if not key or not secret:
            raise BrokerError("paper mode needs ALPACA_API_KEY and ALPACA_SECRET_KEY in .env")
        return AlpacaBroker(key, secret, paper=True)
    if mode == "live":
        if env.get("ALPACA_LIVE_CONFIRM", "") != LIVE_CONFIRM_PHRASE:
            raise BrokerError(
                f"live mode refused: set ALPACA_LIVE_CONFIRM={LIVE_CONFIRM_PHRASE} in .env "
                "once you have reviewed paper-trading results"
            )
        key, secret = env.get("ALPACA_LIVE_API_KEY", ""), env.get("ALPACA_LIVE_SECRET_KEY", "")
        if not key or not secret:
            raise BrokerError("live mode needs ALPACA_LIVE_API_KEY and ALPACA_LIVE_SECRET_KEY")
        log.warning("LIVE TRADING ENABLED: real money")
        return AlpacaBroker(key, secret, paper=False)
    raise BrokerError(f"unknown trading mode {mode!r}")
