"""Command line entry point.

    python -m insider_bot fetch-insiders --quarters 2016q1:2024q4
    python -m insider_bot signals
    python -m insider_bot fetch-prices --start 2015-06-01 --end 2025-01-31
    python -m insider_bot backtest --start 2016-01-01 --split 2022-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from insider_bot import edgar, metrics, prices
from insider_bot.backtest import BacktestConfig, run_backtest
from insider_bot.risk import RiskConfig
from insider_bot.signals import (
    MarketFilterConfig,
    SignalConfig,
    apply_market_filters,
    cluster_buys,
)

BENCHMARK = "SPY"
log = logging.getLogger("insider_bot")


def _paths(data: Path) -> dict[str, Path]:
    return {
        "sec": data / "sec",
        "purchases": data / "purchases.csv",
        "signals": data / "signals_raw.csv",
        "prices": data / "prices",
    }


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


# --------------------------------------------------------------------------- #
def cmd_fetch_insiders(args, p) -> int:
    ua = os.environ.get("SEC_USER_AGENT", "")
    zips = [edgar.download_quarter(q, p["sec"], ua) for q in edgar.parse_quarters(args.quarters)]
    table = edgar.build_purchase_table(zips)
    p["purchases"].parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(p["purchases"], index=False)
    print(f"{len(table):,} open-market purchases -> {p['purchases']}")
    return 0


def cmd_signals(args, p) -> int:
    purchases = pd.read_csv(p["purchases"], parse_dates=["filing_date", "trade_date"],
                            dtype={"insider_cik": str, "issuer_cik": str})
    cfg = SignalConfig(
        min_trade_value=args.min_trade_value,
        min_insiders=args.min_insiders,
        window_days=args.window_days,
    )
    sig = cluster_buys(purchases, cfg)
    sig.to_csv(p["signals"], index=False)
    print(f"{len(sig):,} cluster-buy signals across {sig['ticker'].nunique():,} tickers -> {p['signals']}")
    return 0


def cmd_fetch_prices(args, p) -> int:
    sig = pd.read_csv(p["signals"])
    symbols = sorted(set(sig["ticker"]) | {BENCHMARK})
    missing = prices.fetch_daily_bars(
        symbols,
        start=datetime.fromisoformat(args.start),
        end=datetime.fromisoformat(args.end),
        api_key=os.environ.get("ALPACA_API_KEY", ""),
        secret_key=os.environ.get("ALPACA_SECRET_KEY", ""),
        cache_dir=p["prices"],
        feed=os.environ.get("ALPACA_FEED", "sip"),
        refresh=args.refresh,
    )
    print(f"prices cached for {len(symbols) - len(missing):,}/{len(symbols):,} symbols")
    if missing:
        print(f"no data for {len(missing)} (often delisted - see README on survivorship bias)")
    return 0


def cmd_backtest(args, p) -> int:
    sig = pd.read_csv(p["signals"], parse_dates=["signal_date"])
    px = prices.load_prices(p["prices"])
    if BENCHMARK not in px:
        raise SystemExit(f"{BENCHMARK} prices missing - run fetch-prices first")

    filt = MarketFilterConfig(trend_sma_days=0 if args.no_trend_filter else args.trend_sma)
    sig = apply_market_filters(sig, px, filt)
    print("signal filter results:")
    print(sig["reject_reason"].replace("", "ACCEPTED").value_counts().to_string(), "\n")
    accepted = sig[sig["reject_reason"] == ""]

    bt_cfg = BacktestConfig(hold_days=args.hold_days, slippage_bps=args.slippage_bps)
    risk_cfg = RiskConfig(
        max_position_pct=args.max_position_pct,
        max_positions=args.max_positions,
        stop_loss_pct=args.stop_loss,
    )

    cal = px[BENCHMARK].index
    periods = {"in-sample": (args.start, args.split), "out-of-sample": (args.split, args.end)}
    out_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, (start, end) in periods.items():
        period_cal = cal[(cal >= pd.Timestamp(start)) & (cal < pd.Timestamp(end))]
        if period_cal.empty:
            print(f"{name}: no trading days in range, skipped")
            continue
        period_sig = accepted[
            (accepted["signal_date"] >= pd.Timestamp(start))
            & (accepted["signal_date"] < pd.Timestamp(end))
        ]
        res = run_backtest(period_sig, px, period_cal, bt_cfg, risk_cfg)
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
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="insider_bot")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fetch-insiders", help="download SEC Form 4 data sets")
    s.add_argument("--quarters", required=True, help="e.g. 2016q1:2024q4")

    s = sub.add_parser("signals", help="detect insider cluster buys")
    s.add_argument("--min-trade-value", type=float, default=SignalConfig.min_trade_value)
    s.add_argument("--min-insiders", type=int, default=SignalConfig.min_insiders)
    s.add_argument("--window-days", type=int, default=SignalConfig.window_days)

    s = sub.add_parser("fetch-prices", help="download daily bars from Alpaca")
    s.add_argument("--start", required=True)
    s.add_argument("--end", required=True)
    s.add_argument("--refresh", action="store_true")

    s = sub.add_parser("backtest", help="run in-sample / out-of-sample backtest")
    s.add_argument("--start", required=True)
    s.add_argument("--split", required=True, help="first day of the out-of-sample period")
    s.add_argument("--end", required=True)
    s.add_argument("--hold-days", type=int, default=BacktestConfig.hold_days)
    s.add_argument("--slippage-bps", type=float, default=BacktestConfig.slippage_bps)
    s.add_argument("--max-position-pct", type=float, default=RiskConfig.max_position_pct)
    s.add_argument("--max-positions", type=int, default=RiskConfig.max_positions)
    s.add_argument("--stop-loss", type=float, default=RiskConfig.stop_loss_pct)
    s.add_argument("--trend-sma", type=int, default=MarketFilterConfig.trend_sma_days)
    s.add_argument("--no-trend-filter", action="store_true")
    s.add_argument("--report-dir", default="reports")
    return ap


def main(argv: list[str] | None = None) -> int:
    _load_env()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    p = _paths(Path(args.data_dir))
    handler = {
        "fetch-insiders": cmd_fetch_insiders,
        "signals": cmd_signals,
        "fetch-prices": cmd_fetch_prices,
        "backtest": cmd_backtest,
    }[args.cmd]
    return handler(args, p)
