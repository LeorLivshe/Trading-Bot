"""Command line entry point. All defaults come from config.toml (see --config).

Research (phase 1):
    python -m insider_bot fetch-insiders --quarters 2016q1:2024q4
    python -m insider_bot signals
    python -m insider_bot fetch-prices --start 2015-01-01 --end 2025-01-31
    python -m insider_bot backtest --start 2016-01-01 --split 2022-01-01 --end 2024-12-31

Running the bot (phases 2-4):
    python -m insider_bot check-config
    python -m insider_bot run-daily          # schedule once per weekday, pre-market
    python -m insider_bot status
    python -m insider_bot review             # was the Claude analyst worth it?
    python -m insider_bot reset-kill-switch
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from insider_bot import edgar, metrics, prices
from insider_bot.backtest import run_backtest
from insider_bot.config import ConfigError, Settings, load_settings
from insider_bot.signals import apply_market_filters, cluster_buys

BENCHMARK = "SPY"
log = logging.getLogger("insider_bot")


def _paths(data: Path) -> dict[str, Path]:
    return {
        "sec": data / "sec",
        "purchases": data / "purchases.csv",
        "signals": data / "signals_raw.csv",
        "prices": data / "prices",
        "live_prices": data / "live_prices",
        "state": data / "state.db",
    }


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def _override(obj, **values) -> None:
    for k, v in values.items():
        if v is not None:
            setattr(obj, k, v)


# --------------------------------------------------------------------------- #
# Research commands
# --------------------------------------------------------------------------- #
def cmd_fetch_insiders(args, p, s: Settings) -> int:
    ua = os.environ.get("SEC_USER_AGENT", "")
    zips = [edgar.download_quarter(q, p["sec"], ua) for q in edgar.parse_quarters(args.quarters)]
    table = edgar.build_purchase_table(zips)
    p["purchases"].parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(p["purchases"], index=False)
    print(f"{len(table):,} open-market purchases -> {p['purchases']}")
    return 0


def cmd_signals(args, p, s: Settings) -> int:
    purchases = pd.read_csv(p["purchases"], parse_dates=["filing_date", "trade_date"],
                            dtype={"insider_cik": str, "issuer_cik": str})
    purchases["relationship"] = purchases["relationship"].fillna("")
    _override(s.signals, min_trade_value=args.min_trade_value,
              min_insiders=args.min_insiders, window_days=args.window_days)
    sig = cluster_buys(purchases, s.signals)
    sig.to_csv(p["signals"], index=False)
    print(f"{len(sig):,} cluster-buy signals across {sig['ticker'].nunique():,} tickers -> {p['signals']}")
    return 0


def _alpaca_data_keys() -> tuple[str, str]:
    key = os.environ.get("ALPACA_API_KEY") or os.environ.get("ALPACA_LIVE_API_KEY", "")
    secret = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("ALPACA_LIVE_SECRET_KEY", "")
    return key, secret


def cmd_fetch_prices(args, p, s: Settings) -> int:
    sig = pd.read_csv(p["signals"])
    symbols = sorted(set(sig["ticker"]) | {BENCHMARK})
    key, secret = _alpaca_data_keys()
    missing = prices.fetch_daily_bars(
        symbols, start=datetime.fromisoformat(args.start), end=datetime.fromisoformat(args.end),
        api_key=key, secret_key=secret, cache_dir=p["prices"],
        feed=os.environ.get("ALPACA_FEED", "sip"), refresh=args.refresh,
    )
    print(f"prices cached for {len(symbols) - len(missing):,}/{len(symbols):,} symbols")
    if missing:
        print(f"no data for {len(missing)} (often delisted - see README on survivorship bias)")
    return 0


def cmd_backtest(args, p, s: Settings) -> int:
    sig = pd.read_csv(p["signals"], parse_dates=["signal_date"])
    px = prices.load_prices(p["prices"])
    if BENCHMARK not in px:
        raise SystemExit(f"{BENCHMARK} prices missing - run fetch-prices first")

    _override(s.strategy, hold_days=args.hold_days)
    _override(s.backtest, slippage_bps=args.slippage_bps)
    _override(s.risk, max_position_pct=args.max_position_pct,
              max_positions=args.max_positions, stop_loss_pct=args.stop_loss)
    _override(s.filters, trend_sma_days=0 if args.no_trend_filter else args.trend_sma)

    sig = apply_market_filters(sig, px, s.filters)
    print("signal filter results:")
    print(sig["reject_reason"].replace("", "ACCEPTED").value_counts().to_string(), "\n")
    accepted = sig[sig["reject_reason"] == ""]
    bt_cfg = s.backtest_config()

    cal = px[BENCHMARK].index
    periods = {"in-sample": (args.start, args.split), "out-of-sample": (args.split, args.end)}
    out_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, (start, end) in periods.items():
        period_cal = cal[(cal >= pd.Timestamp(start)) & (cal < pd.Timestamp(end))]
        if period_cal.empty:
            print(f"{name}: no trading days in range, skipped")
            continue
        period_sig = accepted[(accepted["signal_date"] >= pd.Timestamp(start))
                              & (accepted["signal_date"] < pd.Timestamp(end))]
        res = run_backtest(period_sig, px, period_cal, bt_cfg, s.risk)
        bench = metrics.buy_and_hold(px[BENCHMARK], period_cal, bt_cfg.starting_cash)

        print(metrics.format_report(f"{name}: strategy", metrics.summarize(res.equity, res.trades)))
        print(metrics.format_report(f"{name}: {BENCHMARK} buy & hold", metrics.summarize(bench)))
        if not res.trades.empty:
            print("  exit reasons:", res.trades["exit_reason"].value_counts().to_dict())
        if not res.risk_events.empty:
            print("  risk events:", res.risk_events["event"].value_counts().to_dict())
        print()
        slug = name.replace("-", "_")
        pd.concat([res.equity, bench], axis=1).to_csv(out_dir / f"{slug}_equity.csv")
        res.trades.to_csv(out_dir / f"{slug}_trades.csv", index=False)

    print("REMINDER: judge the strategy on OUT-OF-SAMPLE only, and only if you did not")
    print("tune parameters while looking at it. Beat SPY there, after costs, or stop.")
    print(f"details written to {out_dir}/")
    return 0


# --------------------------------------------------------------------------- #
# Bot commands
# --------------------------------------------------------------------------- #
def cmd_check_config(args, p, s: Settings) -> int:
    print(f"config OK ({args.config})")
    print(f"  trading mode : {s.trading.mode}")
    print(f"  analyst mode : {s.analyst.mode} ({s.analyst.model}, effort {s.analyst.effort})")
    print(f"  risk         : {s.risk.max_position_pct:.0%} / ${s.risk.max_position_dollars:,.0f} per position, "
          f"max {s.risk.max_positions} positions, stop {s.risk.stop_loss_pct:.0%}, "
          f"kill at -{s.risk.max_drawdown_kill_pct:.0%}")
    env = {
        "SEC_USER_AGENT": bool(os.environ.get("SEC_USER_AGENT")),
        "ALPACA_API_KEY (paper)": bool(os.environ.get("ALPACA_API_KEY")),
        "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }
    if s.trading.mode == "live":
        env["ALPACA_LIVE_API_KEY"] = bool(os.environ.get("ALPACA_LIVE_API_KEY"))
        env["ALPACA_LIVE_CONFIRM"] = bool(os.environ.get("ALPACA_LIVE_CONFIRM"))
    for k, ok in env.items():
        print(f"  {'set    ' if ok else 'MISSING'} {k}")
    if s.analyst.mode != "off" and not env["ANTHROPIC_API_KEY"]:
        print("  note: no ANTHROPIC_API_KEY; the SDK also accepts an `ant auth login` profile")
    return 0


def _live_price_fetcher(p, s: Settings):
    def fetch(symbols: list[str], today: date) -> dict[str, pd.DataFrame]:
        key, secret = _alpaca_data_keys()
        start = datetime.combine(today - timedelta(days=int(s.trading.price_lookback_days * 1.6)),
                                 datetime.min.time())
        # end yesterday: free SIP data excludes the most recent 15 minutes
        end = datetime.combine(today - timedelta(days=1), datetime.max.time())
        prices.fetch_daily_bars(symbols, start, end, key, secret, p["live_prices"],
                                feed=os.environ.get("ALPACA_FEED", "sip"), refresh=True)
        return prices.load_prices(p["live_prices"], symbols)
    return fetch


def cmd_run_daily(args, p, s: Settings) -> int:
    from insider_bot.analyst import Analyst
    from insider_bot.broker import make_broker
    from insider_bot.live_edgar import EdgarClient, fetch_purchases_for_day
    from insider_bot.state import State
    from insider_bot.trader import RunContext, run_daily

    if args.dry_run:
        s.trading.mode = "dry_run"
    broker = make_broker(s.trading.mode, s.backtest.starting_cash)
    ec = EdgarClient(os.environ.get("SEC_USER_AGENT", ""), s.edgar.request_delay_seconds)
    state = State(p["state"])
    try:
        ctx = RunContext(
            settings=s, broker=broker, state=state, data_dir=Path(args.data_dir),
            report_dir=Path(args.report_dir),
            today=date.fromisoformat(args.date) if args.date else date.today(),
            fetch_day=lambda d: fetch_purchases_for_day(ec, d),
            fetch_prices=_live_price_fetcher(p, s),
            analyst=Analyst(s.analyst) if s.analyst.mode != "off" else None,
            stop_file=Path(args.stop_file),
        )
        rep = run_daily(ctx)
    finally:
        state.close()
    print(f"\n== {rep.day} [{rep.mode}] equity ${rep.equity:,.2f} ==")
    for n in rep.notes:
        print(" -", n)
    print(f"entries: {len(rep.entries)}  exits: {len(rep.exits)}")
    return 0


def cmd_status(args, p, s: Settings) -> int:
    from insider_bot.state import State

    st = State(p["state"])
    try:
        print(f"mode: {s.trading.mode} | analyst: {s.analyst.mode} | "
              f"kill switch: {st.flag('killed') or 'off'} | last EDGAR day: {st.last_processed_day()}")
        pos = st.positions()
        print(f"\npositions ({len(pos)}):")
        for x in pos:
            print(f"  {x['symbol']:<6} {x['status']:<8} qty {x['qty']:g}  entry {x['entry_date'] or '-'}  "
                  f"stop {x['stop_price']:.2f}  last {x['last_price'] or 0:.2f}")
        trades = pd.DataFrame(st.trades())
        if not trades.empty:
            print(f"\nclosed trades: {len(trades)}  win rate {(trades['ret'] > 0).mean():.0%}  "
                  f"avg {trades['ret'].mean():+.2%}  total P&L ${trades['pnl'].sum():,.2f}")
    finally:
        st.close()
    return 0


def cmd_review(args, p, s: Settings) -> int:
    """Compare closed-trade results by analyst verdict (meaningful in shadow mode)."""
    from insider_bot.state import State

    st = State(p["state"])
    try:
        trades = pd.DataFrame(st.trades())
        calls = st.analyst_results()
    finally:
        st.close()
    print(f"analyst calls logged: {len(calls)}")
    if calls:
        res = pd.DataFrame([c["result"] for c in calls])
        print(res["decision"].replace("", "error").value_counts().to_string())
        print(f"tokens used: {int(res['input_tokens'].sum() + res['output_tokens'].sum()):,}")
    if trades.empty:
        print("\nno closed trades yet; come back after some positions have exited")
        return 0
    trades["analyst_decision"] = trades["analyst_decision"].replace("", "none")
    g = trades.groupby("analyst_decision")["ret"].agg(
        trades="count", avg_return="mean", median_return="median",
        win_rate=lambda r: (r > 0).mean())
    print("\nclosed trades by analyst verdict:")
    print(g.to_string())
    print("\nIf 'veto' trades did clearly worse than 'approve' over a meaningful number of\n"
          "trades (think 30+), switching [analyst] mode to \"enforce\" may help. Otherwise,\n"
          "keep it in shadow or turn it off to save cost.")
    return 0


def cmd_reset_kill_switch(args, p, s: Settings) -> int:
    from insider_bot.state import State

    st = State(p["state"])
    try:
        was = st.flag("killed")
        st.set_flag("killed", None)
        st.clear_equity_history()  # drawdown baseline restarts from the next run
    finally:
        st.close()
    print(f"kill switch cleared (was: {was or 'not set'}); drawdown baseline resets on next run")
    return 0


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="insider_bot")
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("fetch-insiders", help="download SEC Form 4 quarterly data sets")
    sp.add_argument("--quarters", required=True, help="e.g. 2016q1:2024q4")

    sp = sub.add_parser("signals", help="detect insider cluster buys (historical)")
    sp.add_argument("--min-trade-value", type=float)
    sp.add_argument("--min-insiders", type=int)
    sp.add_argument("--window-days", type=int)

    sp = sub.add_parser("fetch-prices", help="download daily bars from Alpaca")
    sp.add_argument("--start", required=True)
    sp.add_argument("--end", required=True)
    sp.add_argument("--refresh", action="store_true")

    sp = sub.add_parser("backtest", help="in-sample / out-of-sample backtest")
    sp.add_argument("--start", required=True)
    sp.add_argument("--split", required=True, help="first day of the out-of-sample period")
    sp.add_argument("--end", required=True)
    sp.add_argument("--hold-days", type=int)
    sp.add_argument("--slippage-bps", type=float)
    sp.add_argument("--max-position-pct", type=float)
    sp.add_argument("--max-positions", type=int)
    sp.add_argument("--stop-loss", type=float)
    sp.add_argument("--trend-sma", type=int)
    sp.add_argument("--no-trend-filter", action="store_true")
    sp.add_argument("--report-dir", default="reports")

    sub.add_parser("check-config", help="validate config.toml and show which keys are set")

    sp = sub.add_parser("run-daily", help="the daily trading run")
    sp.add_argument("--dry-run", action="store_true", help="force dry_run mode for this run")
    sp.add_argument("--date", help="override today's date (YYYY-MM-DD), for testing")
    sp.add_argument("--report-dir", default="reports/live")
    sp.add_argument("--stop-file", default="STOP")

    sub.add_parser("status", help="positions, closed trades, kill switch")
    sub.add_parser("review", help="analyst verdicts vs trade outcomes")
    sub.add_parser("reset-kill-switch", help="re-enable trading after a kill-switch event")
    return ap


HANDLERS = {
    "fetch-insiders": cmd_fetch_insiders,
    "signals": cmd_signals,
    "fetch-prices": cmd_fetch_prices,
    "backtest": cmd_backtest,
    "check-config": cmd_check_config,
    "run-daily": cmd_run_daily,
    "status": cmd_status,
    "review": cmd_review,
    "reset-kill-switch": cmd_reset_kill_switch,
}


def main(argv: list[str] | None = None) -> int:
    _load_env()
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    return HANDLERS[args.cmd](args, _paths(Path(args.data_dir)), settings)
