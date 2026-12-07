"""Turn raw insider purchases into tradeable signals.

Two stages:
1. ``cluster_buys``: purely from filings. Fires when several distinct
   officers/directors buy the same stock on the open market within a short
   window. The signal date is the *filing* date (when the public learns about
   it), never the trade date, so the backtest has no look-ahead.
2. ``apply_market_filters``: needs prices. Drops illiquid / penny stocks and,
   optionally, anything not in an uptrend on the signal date.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SIGNAL_COLUMNS = [
    "ticker",
    "signal_date",
    "n_insiders",
    "total_value",
    "insiders",
    "issuer_name",
]


@dataclass
class SignalConfig:
    min_trade_value: float = 25_000  # ignore token purchases
    min_insiders: int = 2  # distinct insiders needed for a "cluster"
    window_days: int = 14  # calendar days the buys must fall within
    cooldown_days: int = 90  # don't re-signal the same ticker inside this
    officers_directors_only: bool = True  # skip pure 10%-owner funds


@dataclass
class MarketFilterConfig:
    min_price: float = 5.0
    min_avg_dollar_volume: float = 5_000_000  # 20-day average
    trend_sma_days: int = 50  # 0 disables the trend filter
    adv_days: int = 20


def cluster_buys(purchases: pd.DataFrame, cfg: SignalConfig) -> pd.DataFrame:
    df = purchases[purchases["value"] >= cfg.min_trade_value]
    if cfg.officers_directors_only:
        rel = df["relationship"].str.lower()
        df = df[rel.str.contains("director") | rel.str.contains("officer")]
    if df.empty:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)

    window = pd.Timedelta(days=cfg.window_days)
    cooldown = pd.Timedelta(days=cfg.cooldown_days)
    rows = []
    for ticker, g in df.sort_values("filing_date").groupby("ticker", sort=False):
        last_signal = None
        for d in g["filing_date"].drop_duplicates():
            if last_signal is not None and d - last_signal <= cooldown:
                continue
            w = g[(g["filing_date"] > d - window) & (g["filing_date"] <= d)]
            n = w["insider_cik"].nunique()
            if n >= cfg.min_insiders:
                rows.append(
                    {
                        "ticker": ticker,
                        "signal_date": d,
                        "n_insiders": int(n),
                        "total_value": float(w["value"].sum()),
                        "insiders": "; ".join(sorted(w["insider_name"].dropna().unique())),
                        "issuer_name": w["issuer_name"].iloc[-1],
                    }
                )
                last_signal = d
    out = pd.DataFrame(rows, columns=SIGNAL_COLUMNS)
    return out.sort_values("signal_date").reset_index(drop=True)


def apply_market_filters(
    signals: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    cfg: MarketFilterConfig,
) -> pd.DataFrame:
    """Keep signals that pass price/liquidity/trend checks *as of* signal_date.

    Adds a ``reject_reason`` column (empty string = accepted) so you can see
    why things were dropped; filter on ``reject_reason == ""``.
    """
    reasons = []
    for row in signals.itertuples(index=False):
        px = prices.get(row.ticker)
        reasons.append(_check(px, row.signal_date, cfg))
    out = signals.copy()
    out["reject_reason"] = reasons
    return out


def _check(px: pd.DataFrame | None, date: pd.Timestamp, cfg: MarketFilterConfig) -> str:
    if px is None or px.empty:
        return "no_price_data"
    hist = px.loc[:date]  # only data known on the signal date
    need = max(cfg.adv_days, cfg.trend_sma_days, 1)
    if len(hist) < need:
        return "insufficient_history"
    close = hist["close"].iloc[-1]
    if close < cfg.min_price:
        return "price_below_min"
    adv = (hist["close"] * hist["volume"]).iloc[-cfg.adv_days :].mean()
    if adv < cfg.min_avg_dollar_volume:
        return "illiquid"
    if cfg.trend_sma_days > 0:
        sma = hist["close"].iloc[-cfg.trend_sma_days :].mean()
        if close <= sma:
            return "below_trend"
    return ""
