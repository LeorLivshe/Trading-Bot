"""Daily price bars from Alpaca, cached as one CSV per symbol."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


def fetch_daily_bars(
    symbols: list[str],
    start: datetime,
    end: datetime,
    api_key: str,
    secret_key: str,
    cache_dir: Path,
    feed: str = "sip",
    batch_size: int = 100,
    refresh: bool = False,
) -> list[str]:
    """Download split/dividend-adjusted daily bars. Returns symbols with no data."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    if not api_key or not secret_key:
        raise ValueError("ALPACA_API_KEY / ALPACA_SECRET_KEY are not set (see .env.example)")

    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = sorted({s.upper() for s in symbols})
    if not refresh:
        todo = [s for s in todo if not _cache_path(cache_dir, s).exists()]
    log.info("fetching %d symbols from Alpaca (%s feed)", len(todo), feed)

    client = StockHistoricalDataClient(api_key, secret_key)
    missing: list[str] = []
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        req = StockBarsRequest(
            symbol_or_symbols=batch,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            adjustment=Adjustment.ALL,
            feed=DataFeed(feed),
        )
        try:
            df = client.get_stock_bars(req).df
        except Exception as exc:  # one bad batch shouldn't kill the run
            log.warning("batch %d failed: %s", i // batch_size, exc)
            missing.extend(batch)
            continue
        got = set()
        if not df.empty:
            df = df.reset_index()
            df["date"] = (
                pd.to_datetime(df["timestamp"], utc=True)
                .dt.tz_convert("America/New_York")
                .dt.tz_localize(None)
                .dt.normalize()
            )
            for sym, g in df.groupby("symbol"):
                g[["date", *PRICE_COLUMNS]].to_csv(_cache_path(cache_dir, sym), index=False)
                got.add(sym)
        missing.extend(s for s in batch if s not in got)
        log.info("batch %d: %d/%d symbols", i // batch_size, len(got), len(batch))
    return missing


def _cache_path(cache_dir: Path, symbol: str) -> Path:
    return cache_dir / f"{symbol.replace('/', '_')}.csv"


def load_prices(cache_dir: Path, symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    paths = (
        [_cache_path(cache_dir, s) for s in symbols]
        if symbols is not None
        else sorted(cache_dir.glob("*.csv"))
    )
    out = {}
    for p in paths:
        if p.exists():
            df = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
            out[p.stem] = df[PRICE_COLUMNS].astype(float)
    return out
