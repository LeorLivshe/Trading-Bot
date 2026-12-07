# insider_bot

An automated US-stock trading bot that follows **clusters of insider buying**: several
officers or directors of the same company buying its stock on the open market within a
short window. Claude (Anthropic API) reviews each signal as a second opinion. Every
order passes hard risk limits.

```
SEC EDGAR (daily Form 4s) ─▶ cluster-buy signals ─▶ price / liquidity / trend filters
        ─▶ Claude analyst (shadow or enforce) ─▶ risk limits & sizing ─▶ Alpaca order + stop-loss
```

**Safe by default:** paper trading (fake money), Claude in *shadow* mode (logged, not
acted on), and live trading locked behind two separate switches.

---

## Setup checklist (on your computer, about 15 minutes)

1. **Install** (Python 3.11+):
   ```bash
   git clone https://github.com/LeorLivshe/trading-bot && cd trading-bot
   python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env                                   # Windows: copy .env.example .env
   ```
2. **Get keys** and put them in `.env`:
   - **Alpaca paper keys**: sign up at alpaca.markets → *Paper Trading* → API keys.
   - **Anthropic API key**: console.anthropic.com → API keys (or run `ant auth login`).
   - **SEC_USER_AGENT**: your name and email (SEC rule for automated access).
3. **Check:** `python -m insider_bot check-config`
4. **Test the plumbing** without sending orders:
   `python -m insider_bot run-daily --dry-run`
5. **Backtest** the strategy (see [Research](#research-backtesting)). Don't skip this.
6. **Schedule** the daily run for paper trading (see [Scheduling](#scheduling)).

---

## Changing settings: `config.toml`

Every tunable setting is in `config.toml`, with comments. Edit it, then run
`python -m insider_bot check-config`: typos and out-of-range values are rejected.

| You want to… | Change |
|---|---|
| Go from paper to real money | `[trading] mode = "live"` **and** the live lines in `.env` (see below) |
| Test without sending any orders | `[trading] mode = "dry_run"`, or `run-daily --dry-run` |
| Let Claude actually block trades | `[analyst] mode = "enforce"` |
| Turn Claude off (no API cost) | `[analyst] mode = "off"` |
| Make Claude cheaper | `effort = "low"`, `news_search = false`, or `model = "claude-sonnet-5-5"` |
| Risk less per trade | `[risk] max_position_pct`, `max_position_dollars` |
| Tighter or looser stop-loss | `[risk] stop_loss_pct` |
| Hold longer or shorter | `[strategy] hold_days` |
| Stricter signals | `[signals] min_insiders`, `min_trade_value` |
| Allow stocks in a downtrend | `[filters] trend_sma_days = 0` |

## Safety switches

| Switch | Effect |
|---|---|
| Create a file named `STOP` in the project folder | No new entries; exits and stops keep working. Delete the file to resume. |
| Drawdown kill switch (`max_drawdown_kill_pct`) | Sells everything and stops trading until you run `python -m insider_bot reset-kill-switch` |
| Daily-loss halt (`daily_loss_halt_pct`) | Skips new entries the day after a bad day |
| Stop-loss | A GTC stop order at the broker goes with every entry, so it works even if your computer is off |
| Live trading | Needs `mode = "live"` **and** `ALPACA_LIVE_CONFIRM=I-ACCEPT-THE-RISK` **and** separate live keys |

## Daily operation

```bash
python -m insider_bot run-daily     # the scheduled job; writes reports/live/YYYY-MM-DD.md
python -m insider_bot status        # positions, closed trades, P&L, kill switch
python -m insider_bot review        # did Claude's vetoes predict losers?
```

Each run:
1. Syncs with Alpaca (detects fills and stop-outs).
2. Applies the risk checks.
3. Cancels entry orders that never filled.
4. Closes positions held longer than `hold_days`.
5. Reads the previous day's SEC filings and detects new cluster buys.
6. Applies the filters and asks Claude.
7. Places limit orders, each with a stop-loss attached.

## Scheduling

Run once per weekday **before the US market opens**, after the SEC has posted the
previous day's filings. 8:00–9:00 a.m. New York time works.

**macOS / Linux** (`crontab -e`). Cron uses your computer's time zone. This line runs
at 8:15 a.m. local time; adjust it if you're not on New York time:
```
15 8 * * 1-5 /full/path/to/trading-bot/scripts/run_daily.sh
```

**Windows**: Task Scheduler → Create Basic Task → Weekly, Mon–Fri, 8:15 a.m. →
Start a program → `C:\full\path\to\trading-bot\scripts\run_daily.bat`.

Logs go to `logs/`, reports to `reports/live/`. The computer must be on at that time.
Stop-losses don't depend on it: they live at Alpaca.

## Recommended progression

| Stage | Settings | Move on when |
|---|---|---|
| 1. Backtest | — | Out-of-sample results beat SPY after costs |
| 2. Paper + shadow analyst | `mode = "paper"`, `analyst.mode = "shadow"` | 2–3 months, 30+ closed trades, results close to the backtest |
| 3. Paper + enforce (optional) | `analyst.mode = "enforce"` | Only if `review` shows that vetoed trades did clearly worse |
| 4. Live, small | `mode = "live"`, small `max_position_dollars` | Never risk money you can't afford to lose |

**Why Claude isn't backtested:** Claude's training data includes how these stocks moved
afterwards, so a historical test of its judgement is contaminated by hindsight. Shadow
mode measures it honestly, going forward.

**API cost:** each signal costs one news search plus one verdict call. With the
defaults (Opus 5.5, medium effort, `max_calls_per_day = 20`), expect cents to low
dollars per day. Cluster buys passing the filters are typically a handful per week.

---

## Research (backtesting)

```bash
python -m insider_bot fetch-insiders --quarters 2016q1:2024q4     # SEC quarterly data sets
python -m insider_bot signals
python -m insider_bot fetch-prices --start 2015-01-01 --end 2025-01-31
python -m insider_bot backtest --start 2016-01-01 --split 2022-01-01 --end 2024-12-31
```

The backtest uses the same `config.toml` and the same risk module as the live bot.
Command-line flags (`--hold-days`, `--stop-loss`, … see `--help`) override the config
for that run only.

Backtest rules are deliberately pessimistic:
- Signals are dated to the filing date, never the trade date.
- Entries fill at the next day's open, with 10 bps slippage per side.
- A stop that gaps fills at the open, not at the stop price.

**Known biases:**
- **Survivorship.** Delisted stocks often lack price data. They're dropped, which
  flatters results.
- **Overfitting.** Pick parameters on the in-sample years only, then run out-of-sample
  once.
- **Ticker changes.** A ticker that changed after the filing can miss its price data.

## Project layout

| File | Purpose |
|---|---|
| `config.toml` | every setting |
| `insider_bot/edgar.py` | SEC quarterly data sets (backtests) |
| `insider_bot/live_edgar.py` | daily Form 4 feed (live) |
| `insider_bot/signals.py` | cluster detection and market filters |
| `insider_bot/analyst.py` | Claude analyst (prompt, schema, verdict handling) |
| `insider_bot/risk.py` | hard limits, shared by backtest and live |
| `insider_bot/broker.py` | Alpaca paper/live and dry-run, live-mode gate |
| `insider_bot/trader.py` | the daily run |
| `insider_bot/state.py` | SQLite state (`data/state.db`) |
| `insider_bot/backtest.py`, `metrics.py` | backtest engine and statistics |

## Tests

```bash
pytest -q    # fully offline: synthetic filings, prices, fake broker, fake Claude
```

## Disclaimer

For personal research and use. Not investment advice. Automated trading can lose money
quickly. Managing money for other people generally requires registration (for example
as an investment adviser).
