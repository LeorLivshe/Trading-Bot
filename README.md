# insider_bot: phase 1 (data, signals, backtest)

Research pipeline for a US-stock strategy that follows **clusters of insider buying**
(several officers/directors buying their own company's stock on the open market within
a short window), filtered by liquidity and trend, with hard risk limits.

Phase 1 answers one question: **does this beat buying SPY, after costs, on data it was
not tuned on?** If not, stop here. Do not add Claude or real money to a strategy that
does not work.

```
SEC Form 4 data ──▶ cluster-buy signals ──▶ price / liquidity / trend filters ──▶ backtest + risk limits
 (fetch-insiders)      (signals)              (backtest, using fetch-prices)      vs SPY buy & hold
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then fill it in
```

- **SEC_USER_AGENT**: SEC requires a name and email for automated downloads.
- **ALPACA_API_KEY / ALPACA_SECRET_KEY**: free Alpaca account → *Paper Trading* →
  API keys. Paper keys are all you need for now. Never put live-trading keys here.

## Run

```bash
# 1. ~9 years of Form 4 data (one ZIP per quarter, roughly 10-50 MB each)
python -m insider_bot fetch-insiders --quarters 2016q1:2024q4

# 2. Detect cluster buys (defaults: ≥2 insiders, ≥$25k each, within 14 days)
python -m insider_bot signals

# 3. Daily bars for every signalled ticker + SPY (start ~1 year early for the trend filter)
python -m insider_bot fetch-prices --start 2015-01-01 --end 2025-01-31

# 4. Backtest: tune on 2016-2021, then judge ONLY on 2022-2024
python -m insider_bot backtest --start 2016-01-01 --split 2022-01-01 --end 2024-12-31
```

Results print to the terminal. Equity curves and per-trade CSVs go to `reports/`.

Useful variations (`--help` on any command lists all flags):

```bash
python -m insider_bot signals --min-insiders 3 --min-trade-value 100000
python -m insider_bot backtest ... --hold-days 120 --stop-loss 0.15 --no-trend-filter
```

## Backtest rules (deliberately pessimistic)

| Rule | Default |
|---|---|
| Signal date | the insider **filing** date (when it became public), never the trade date |
| Entry | next trading day's **open**, plus 10 bps slippage |
| Position size | 5% of equity, at most 15 positions |
| Stop-loss | −10% from entry; gaps fill at the open, not the stop price |
| Time exit | close after 60 trading days |
| Daily-loss halt | no new entries the day after a −2% day |
| Kill switch | −15% from peak equity: sell everything, stop trading |

The limits live in `insider_bot/risk.py`. The future live trader will use the same
module, so the limits you test are the limits that run.

## Known biases (read before trusting a number)

1. **Survivorship.** Companies that were delisted (bankrupt, acquired) often have no
   price data. Those signals are dropped as `no_price_data`, which flatters results
   because many of them ended badly. `fetch-prices` reports how many symbols are missing.
2. **Overfitting.** Every time you change a parameter after looking at
   out-of-sample results, that period stops being out-of-sample. Decide your parameters
   on the in-sample period, then run out-of-sample **once**.
3. **Ticker changes.** Form 4 records the ticker at filing time. If it changed later,
   the price lookup can miss it.
4. **Daily bars.** Intraday stop fills are approximated from the day's low and open.

## Tests

```bash
pytest -q     # offline: synthetic SEC files and prices, no API keys needed
```

## Next phases

2. **Claude analyst.** For each accepted signal, send Claude (Anthropic API) the
   filings and recent news. It returns structured JSON (`thesis`, `red_flags`,
   `confidence`, `veto`). It can only veto or shrink a trade. Backtest whether the
   vetoes helped.
3. **Paper trading** on Alpaca for 6-8+ weeks with the same risk module.
4. **Small live account**, only if paper results match the backtest.
