"""The daily run. Schedule it once per weekday before the US market opens.

Order of operations (exits before entries, safety checks first):
 1. Sync with the broker: detect fills, stopped-out positions.
 2. Risk: kill switch (drawdown), daily-loss halt, STOP file, blocked account.
 3. Cancel stale unfilled entry orders; time-exit positions held too long.
 4. Pull new Form 4 filings from EDGAR, detect new cluster buys.
 5. Filter (price, liquidity, trend) -> Claude analyst -> risk sizing -> orders.
 6. Write a daily report.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from insider_bot.analyst import Analyst, AnalystResult, apply_verdict, build_signal_brief
from insider_bot.config import Settings
from insider_bot.edgar import PURCHASE_COLUMNS
from insider_bot.risk import RiskManager
from insider_bot.signals import apply_market_filters, cluster_buys
from insider_bot.state import State

log = logging.getLogger(__name__)


@dataclass
class RunContext:
    settings: Settings
    broker: object
    state: State
    data_dir: Path
    report_dir: Path
    today: date
    # injected so tests can run offline
    fetch_day: Callable[[date], pd.DataFrame | None]
    fetch_prices: Callable[[list[str], date], dict[str, pd.DataFrame]]
    analyst: Analyst | None = None
    stop_file: Path = Path("STOP")


@dataclass
class RunReport:
    day: date
    mode: str
    notes: list[str] = field(default_factory=list)
    entries: list[dict] = field(default_factory=list)
    exits: list[dict] = field(default_factory=list)
    signals: list[dict] = field(default_factory=list)
    equity: float = 0.0

    def note(self, msg: str):
        log.info(msg)
        self.notes.append(msg)


def trading_days_between(start: str, end: date) -> int:
    return int(np.busday_count(pd.Timestamp(start).date(), end))


# --------------------------------------------------------------------------- #
def run_daily(ctx: RunContext) -> RunReport:
    s, st, br = ctx.settings, ctx.state, ctx.broker
    rep = RunReport(ctx.today, s.trading.mode)
    today_s = ctx.today.isoformat()

    # 1. sync --------------------------------------------------------------- #
    broker_pos = br.positions()
    _sync_positions(ctx, broker_pos, rep)

    # 2. risk --------------------------------------------------------------- #
    acct = br.account()
    rep.equity = acct.equity
    st.record_equity(today_s, acct.equity)
    allow_entries = True

    if st.flag("killed"):
        rep.note(f"KILL SWITCH is active since {st.flag('killed')}: no trading. "
                 "Run `python -m insider_bot reset-kill-switch` after reviewing.")
        allow_entries = False
    else:
        peak = st.peak_equity() or acct.equity
        dd = acct.equity / peak - 1 if peak else 0.0
        if dd <= -s.risk.max_drawdown_kill_pct:
            rep.note(f"KILL SWITCH: drawdown {dd:.1%} from peak ${peak:,.0f}. Closing everything.")
            br.close_all()
            for p in st.positions():
                if p["status"] == "open":
                    bp = broker_pos.get(p["symbol"])
                    px = bp.current_price if bp else p["last_price"]
                    st.record_trade(p, today_s, px, bp.avg_entry_price if bp else p["limit_price"], "kill_switch")
                st.remove_position(p["symbol"])
            st.set_flag("killed", today_s)
            allow_entries = False

    day_ret = acct.equity / acct.last_equity - 1 if acct.last_equity else 0.0
    if allow_entries and day_ret <= -s.risk.daily_loss_halt_pct:
        rep.note(f"daily-loss halt: last session {day_ret:.1%}; no new entries today")
        allow_entries = False
    if allow_entries and ctx.stop_file.exists():
        rep.note(f"{ctx.stop_file} file present: new entries paused (exits still run)")
        allow_entries = False
    if allow_entries and acct.trading_blocked:
        rep.note("broker reports the account is blocked from trading")
        allow_entries = False

    if not st.flag("killed"):
        # 3. housekeeping ---------------------------------------------- #
        _cancel_stale_entries(ctx, rep)
        _time_exits(ctx, broker_pos, rep)

    # 4. new filings & signals --------------------------------------------- #
    new_days = _ingest_edgar(ctx, rep)
    signals = _new_signals(ctx, new_days, rep)

    # 5. evaluate & enter --------------------------------------------------- #
    if signals.empty:
        rep.note("no new signals")
    else:
        _evaluate_and_enter(ctx, signals, acct, allow_entries, rep)

    # 6. report -------------------------------------------------------------- #
    _write_report(ctx, rep)
    return rep


# --------------------------------------------------------------------------- #
def _sync_positions(ctx: RunContext, broker_pos: dict, rep: RunReport) -> None:
    st, today_s = ctx.state, ctx.today.isoformat()
    for p in st.positions():
        bp = broker_pos.get(p["symbol"])
        if p["status"] == "pending" and bp is not None:
            st.mark_open(p["symbol"], p["submitted"], bp.qty, bp.current_price)
            rep.note(f"filled: {p['symbol']} x{bp.qty:g} @ ~${bp.avg_entry_price:,.2f}")
        elif p["status"] == "open" and bp is None:
            # gone at the broker: stop-loss triggered (or closed by hand)
            exit_px = p["stop_price"] or p["last_price"]
            st.record_trade(p, today_s, exit_px, p["limit_price"], "stop_or_manual")
            st.remove_position(p["symbol"])
            rep.exits.append({"symbol": p["symbol"], "reason": "stop_or_manual", "price": exit_px})
            rep.note(f"{p['symbol']} no longer held (stop-loss hit or closed manually)")
        elif p["status"] == "open" and bp is not None:
            st.update_price(p["symbol"], bp.current_price)
    # positions at the broker the bot doesn't know about are left alone
    known = {p["symbol"] for p in st.positions()}
    for sym in broker_pos:
        if sym not in known:
            rep.note(f"note: {sym} is held at the broker but not managed by the bot; ignoring it")


def _cancel_stale_entries(ctx: RunContext, rep: RunReport) -> None:
    max_days = ctx.settings.strategy.cancel_unfilled_after_days
    for p in ctx.state.positions("pending"):
        if trading_days_between(p["submitted"], ctx.today) >= max_days:
            try:
                ctx.broker.cancel(p["order_id"])
            except Exception as exc:  # already filled/cancelled
                log.warning("cancel %s failed: %s", p["order_id"], exc)
            ctx.state.remove_position(p["symbol"])
            rep.note(f"cancelled unfilled entry for {p['symbol']}")


def _time_exits(ctx: RunContext, broker_pos: dict, rep: RunReport) -> None:
    hold = ctx.settings.strategy.hold_days
    for p in ctx.state.positions("open"):
        if trading_days_between(p["entry_date"], ctx.today) < hold:
            continue
        bp = broker_pos.get(p["symbol"])
        try:
            ctx.broker.close(p["symbol"])
        except Exception as exc:
            rep.note(f"time exit for {p['symbol']} FAILED: {exc}")
            continue
        px = bp.current_price if bp else p["last_price"]
        entry = bp.avg_entry_price if bp else p["limit_price"]
        ctx.state.record_trade(p, ctx.today.isoformat(), px, entry, "time_exit")
        ctx.state.remove_position(p["symbol"])
        rep.exits.append({"symbol": p["symbol"], "reason": "time_exit", "price": px})
        rep.note(f"time exit: {p['symbol']} after {hold}+ trading days")


def _ingest_edgar(ctx: RunContext, rep: RunReport) -> list[date]:
    st = ctx.state
    last = st.last_processed_day()
    start = max(last + timedelta(days=1) if last else date.min,
                ctx.today - timedelta(days=ctx.settings.edgar.max_backfill_days))
    path = ctx.data_dir / "live_purchases.csv"
    existing = (pd.read_csv(path, parse_dates=["filing_date", "trade_date"],
                            dtype={"insider_cik": str, "issuer_cik": str})
                if path.exists() else pd.DataFrame(columns=PURCHASE_COLUMNS))
    new_days, frames = [], []
    d = start
    while d < ctx.today:  # today's index isn't complete until tonight
        if d.weekday() < 5:
            df = ctx.fetch_day(d)
            if df is not None:
                frames.append(df)
                st.mark_day(d, len(df))
                new_days.append(d)
                rep.note(f"EDGAR {d}: {len(df)} insider purchases")
            elif (ctx.today - d).days >= 3:  # holiday: no index will ever appear
                st.mark_day(d, 0)
        d += timedelta(days=1)
    if frames:
        all_p = pd.concat([existing, *frames], ignore_index=True).drop_duplicates()
        cutoff = pd.Timestamp(ctx.today) - pd.Timedelta(days=400)
        all_p = all_p[all_p["filing_date"] >= cutoff]
        ctx.data_dir.mkdir(parents=True, exist_ok=True)
        all_p.to_csv(path, index=False)
    return new_days


def _new_signals(ctx: RunContext, new_days: list[date], rep: RunReport) -> pd.DataFrame:
    path = ctx.data_dir / "live_purchases.csv"
    if not new_days or not path.exists():
        return pd.DataFrame()
    purchases = pd.read_csv(path, parse_dates=["filing_date", "trade_date"],
                            dtype={"insider_cik": str, "issuer_cik": str})
    for c in ("relationship", "title", "insider_name", "issuer_name"):
        purchases[c] = purchases[c].fillna("")
    sig = cluster_buys(purchases, ctx.settings.signals)
    days = {pd.Timestamp(d) for d in new_days}
    sig = sig[sig["signal_date"].isin(days)]
    sig = sig[[not ctx.state.seen_signal(t, str(d.date()))
               for t, d in zip(sig["ticker"], sig["signal_date"])]]
    if not sig.empty:
        rep.note(f"{len(sig)} new cluster-buy signal(s): {', '.join(sig['ticker'])}")
    sig.attrs["purchases"] = purchases
    return sig


def _evaluate_and_enter(ctx: RunContext, sig: pd.DataFrame, acct, allow_entries: bool,
                        rep: RunReport) -> None:
    s, st, today_s = ctx.settings, ctx.state, ctx.today.isoformat()
    purchases = sig.attrs["purchases"]
    prices = ctx.fetch_prices(sorted(sig["ticker"]), ctx.today)
    sig = apply_market_filters(sig, prices, s.filters).sort_values("total_value", ascending=False)

    risk = RiskManager(s.risk)
    n_held = len(st.positions())
    opened = 0
    cash = acct.cash

    for row in sig.itertuples(index=False):
        sd = str(pd.Timestamp(row.signal_date).date())
        info = {"ticker": row.ticker, "signal_date": sd, "n_insiders": int(row.n_insiders),
                "total_value": float(row.total_value)}
        if row.reject_reason:
            st.record_signal(row.ticker, sd, "rejected", row.reject_reason, row.n_insiders, row.total_value)
            rep.signals.append({**info, "status": "rejected", "reason": row.reject_reason})
            continue

        # Claude analyst ---------------------------------------------------- #
        verdict: AnalystResult | None = None
        if ctx.analyst and s.analyst.mode != "off":
            if st.analyst_calls_on(today_s) < s.analyst.max_calls_per_day:
                window = purchases[
                    (purchases["ticker"] == row.ticker)
                    & (purchases["filing_date"] > pd.Timestamp(sd) - pd.Timedelta(days=s.signals.window_days))
                    & (purchases["filing_date"] <= pd.Timestamp(sd))
                ]
                brief = build_signal_brief({**info, "issuer_name": row.issuer_name}, window, prices.get(row.ticker))
                verdict = ctx.analyst.review({**info, "issuer_name": row.issuer_name}, brief)
                st.record_analyst(row.ticker, sd, s.analyst.mode, verdict.to_json())
                info["analyst"] = (f"{verdict.decision} (conf {verdict.confidence:.2f}, "
                                   f"size x{verdict.size_scale:.2f})" if verdict.ok else f"error: {verdict.error}")
                info["thesis"] = verdict.thesis
            else:
                info["analyst"] = "skipped: daily call limit"
        take, scale, why = apply_verdict(verdict, s.analyst)

        # risk & sizing ----------------------------------------------------- #
        if take and not allow_entries:
            take, why = False, "entries_paused"
        if take and row.ticker in {p["symbol"] for p in st.positions()}:
            take, why = False, "already_held"
        if take:
            ok, why = risk.can_open(n_held)
            take = ok
        if take and opened >= s.risk.max_new_positions_per_day:
            take, why = False, "max_new_positions_per_day"

        if take:
            last_close = float(prices[row.ticker]["close"].iloc[-1])
            limit = last_close * (1 + s.strategy.entry_limit_buffer_pct)
            dollars = risk.position_dollars(acct.equity, cash, scale)
            qty = math.floor(dollars / limit)
            if qty < 1:
                take, why = False, "size_below_one_share"
        if not take:
            st.record_signal(row.ticker, sd, "skipped", why, row.n_insiders, row.total_value)
            rep.signals.append({**info, "status": "skipped", "reason": why})
            continue

        stop = limit * (1 - s.risk.stop_loss_pct)
        try:
            oid = ctx.broker.buy_with_stop(row.ticker, qty, limit, stop)
        except Exception as exc:
            st.record_signal(row.ticker, sd, "error", f"order failed: {exc}", row.n_insiders, row.total_value)
            rep.signals.append({**info, "status": "error", "reason": str(exc)})
            continue
        decision = verdict.decision if verdict and verdict.ok else ""
        if s.trading.mode != "dry_run":
            st.add_pending(row.ticker, oid, sd, today_s, qty, limit, stop, decision)
        st.record_signal(row.ticker, sd, "ordered", "", row.n_insiders, row.total_value)
        n_held += 1
        opened += 1
        cash -= qty * limit
        entry = {**info, "status": "ordered", "qty": qty, "limit": round(limit, 2), "stop": round(stop, 2)}
        rep.entries.append(entry)
        rep.signals.append(entry)


def _write_report(ctx: RunContext, rep: RunReport) -> Path:
    ctx.report_dir.mkdir(parents=True, exist_ok=True)
    path = ctx.report_dir / f"{rep.day.isoformat()}.md"
    lines = [f"# Daily run {rep.day} ({rep.mode})", "", f"Account equity: ${rep.equity:,.2f}", "",
             "## Notes", *([f"- {n}" for n in rep.notes] or ["- none"]), "", "## Signals"]
    if rep.signals:
        for sgl in rep.signals:
            lines.append(f"- **{sgl['ticker']}** ({sgl['n_insiders']} insiders, ${sgl['total_value']:,.0f}): "
                         f"{sgl['status']}{' - ' + sgl['reason'] if sgl.get('reason') else ''}"
                         f"{' | analyst: ' + sgl['analyst'] if sgl.get('analyst') else ''}")
            if sgl.get("thesis"):
                lines.append(f"  - {sgl['thesis']}")
    else:
        lines.append("- none")
    lines += ["", "## Open positions"]
    held = ctx.state.positions()
    lines += [f"- {p['symbol']}: {p['status']}, qty {p['qty']:g}, entry {p['entry_date'] or 'pending'}, "
              f"stop ${p['stop_price']:,.2f}" for p in held] or ["- none"]
    path.write_text("\n".join(lines) + "\n")
    log.info("report written to %s", path)
    return path
