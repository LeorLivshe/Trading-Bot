"""Offline tests: synthetic SEC files and synthetic prices, no network."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest

from insider_bot import edgar, metrics
from insider_bot.backtest import BacktestConfig, run_backtest
from insider_bot.cli import main
from insider_bot.risk import RiskConfig, RiskManager
from insider_bot.signals import (
    MarketFilterConfig,
    SignalConfig,
    apply_market_filters,
    cluster_buys,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _tsv(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    return df.to_csv(sep="\t", index=False)


@pytest.fixture
def sec_zip(tmp_path):
    """Three insiders buy ACME within a week; one sale and one tiny buy as noise."""
    sub = [
        {"ACCESSION_NUMBER": a, "FILING_DATE": f, "PERIOD_OF_REPORT": f, "DOCUMENT_TYPE": t,
         "ISSUERCIK": "1", "ISSUERNAME": "Acme Corp", "ISSUERTRADINGSYMBOL": tk}
        for a, f, t, tk in [
            ("A1", "04-MAR-2021", "4", "acme"),
            ("A2", "08-MAR-2021", "4", "ACME"),
            ("A3", "09-MAR-2021", "4", "ACME"),
            ("A4", "09-MAR-2021", "4", "ACME"),   # a sale
            ("A5", "10-MAR-2021", "3", "ACME"),   # Form 3, ignored
            ("A6", "11-MAR-2021", "4", "NONE"),   # no ticker
        ]
    ]
    trans = [
        {"ACCESSION_NUMBER": a, "NONDERIV_TRANS_SK": i, "TRANS_DATE": d, "TRANS_CODE": c,
         "TRANS_SHARES": s, "TRANS_PRICEPERSHARE": p, "TRANS_ACQUIRED_DISP_CD": ad}
        for i, (a, d, c, s, p, ad) in enumerate([
            ("A1", "02-MAR-2021", "P", "10000", "20", "A"),
            ("A2", "05-MAR-2021", "P", "5000", "21", "A"),
            ("A3", "08-MAR-2021", "P", "100", "21", "A"),   # $2.1k: too small
            ("A4", "08-MAR-2021", "S", "9000", "21", "D"),
            ("A5", "08-MAR-2021", "P", "9000", "21", "A"),
            ("A6", "08-MAR-2021", "P", "9000", "21", "A"),
        ])
    ]
    owners = [
        {"ACCESSION_NUMBER": a, "RPTOWNERCIK": c, "RPTOWNERNAME": n,
         "RPTOWNER_RELATIONSHIP": r, "RPTOWNER_TITLE": ""}
        for a, c, n, r in [
            ("A1", "100", "Alice CEO", "Officer"),
            ("A2", "200", "Bob Dir", "Director"),
            ("A3", "300", "Carol CFO", "Officer"),
            ("A4", "400", "Dan", "Director"),
            ("A5", "500", "Eve", "Director"),
            ("A6", "600", "Fay", "Director"),
        ]
    ]
    path = tmp_path / "2021q1_form345.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("SUBMISSION.tsv", _tsv(sub))
        zf.writestr("NONDERIV_TRANS.tsv", _tsv(trans))
        zf.writestr("REPORTINGOWNER.tsv", _tsv(owners))
    return path


def make_prices(start="2020-06-01", end="2021-12-31", drift=0.0005, seed=0, base=20.0):
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    close = base * np.exp(np.cumsum(drift + rng.normal(0, 0.01, len(days))))
    open_ = close * (1 + rng.normal(0, 0.002, len(days)))
    df = pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close) * 1.005,
         "low": np.minimum(open_, close) * 0.995, "close": close,
         "volume": np.full(len(days), 1_000_000.0)},
        index=days,
    )
    df.index.name = "date"
    return df


# --------------------------------------------------------------------------- #
# EDGAR parsing
# --------------------------------------------------------------------------- #
def test_parse_quarters():
    assert edgar.parse_quarters("2020q3:2021q2") == ["2020q3", "2020q4", "2021q1", "2021q2"]
    assert edgar.parse_quarters("2020q1, 2020q3") == ["2020q1", "2020q3"]
    with pytest.raises(ValueError):
        edgar.parse_quarters("2020q5")


def test_extract_purchases_keeps_only_form4_open_market_buys(sec_zip):
    df = edgar.load_purchases_from_zip(sec_zip)
    assert sorted(df["accession"]) == ["A1", "A2", "A3"]
    assert set(df["ticker"]) == {"ACME"}  # lower-case ticker normalized
    a1 = df.set_index("accession").loc["A1"]
    assert a1["value"] == 200_000
    assert a1["filing_date"] == pd.Timestamp("2021-03-04")


def test_download_requires_contact_user_agent(tmp_path):
    with pytest.raises(ValueError):
        edgar.download_quarter("2021q1", tmp_path, user_agent="")


# --------------------------------------------------------------------------- #
# Signals
# --------------------------------------------------------------------------- #
def test_cluster_signal_dated_on_filing_not_trade(sec_zip):
    purchases = edgar.load_purchases_from_zip(sec_zip)
    sig = cluster_buys(purchases, SignalConfig(min_trade_value=25_000, min_insiders=2))
    assert len(sig) == 1
    row = sig.iloc[0]
    # second qualifying insider (Bob) filed on Mar 8 -> that's when it is public
    assert row["signal_date"] == pd.Timestamp("2021-03-08")
    assert row["n_insiders"] == 2  # Carol's $2.1k buy was too small


def test_cluster_needs_enough_insiders(sec_zip):
    purchases = edgar.load_purchases_from_zip(sec_zip)
    assert cluster_buys(purchases, SignalConfig(min_insiders=3)).empty


def test_market_filters():
    px = {"UP": make_prices(drift=0.002), "DOWN": make_prices(drift=-0.003, seed=1),
          "PENNY": make_prices(base=1.0, seed=2)}
    sig = pd.DataFrame({"ticker": ["UP", "DOWN", "PENNY", "GONE"],
                        "signal_date": pd.Timestamp("2021-03-08")})
    out = apply_market_filters(sig, px, MarketFilterConfig(min_avg_dollar_volume=1_000_000))
    reasons = dict(zip(out["ticker"], out["reject_reason"]))
    assert reasons == {"UP": "", "DOWN": "below_trend", "PENNY": "price_below_min",
                       "GONE": "no_price_data"}


# --------------------------------------------------------------------------- #
# Risk & backtest
# --------------------------------------------------------------------------- #
def test_risk_manager_limits():
    rm = RiskManager(RiskConfig(max_positions=2, daily_loss_halt_pct=0.02,
                                max_drawdown_kill_pct=0.10))
    assert rm.can_open(1) == (True, "")
    assert rm.can_open(2)[1] == "max_positions"
    assert rm.position_dollars(100_000, 1_000_000, scale=5.0) == 5_000  # scale capped at 1
    rm.end_of_day(pd.Timestamp("2021-01-04"), 100_000)
    rm.end_of_day(pd.Timestamp("2021-01-05"), 97_000)  # -3% day
    assert rm.can_open(0)[1] == "daily_loss_halt"
    assert rm.end_of_day(pd.Timestamp("2021-01-06"), 89_000)  # -11% from peak
    assert rm.can_open(0)[1] == "kill_switch"


def test_backtest_enters_next_day_and_time_exits():
    px = {"ACME": make_prices(drift=0.001)}
    cal = px["ACME"].loc["2021-01-01":].index
    sig = pd.DataFrame({"ticker": ["ACME"], "signal_date": [pd.Timestamp("2021-03-08")]})
    res = run_backtest(sig, px, cal, BacktestConfig(hold_days=20),
                       RiskConfig(stop_loss_pct=0.5))
    t = res.trades.iloc[0]
    assert t["entry_date"] == pd.Timestamp("2021-03-09")  # strictly after signal
    assert t["exit_reason"] == "time_exit" and t["days_held"] == 20
    # position capped at 5% of equity
    assert t["shares"] * t["entry_price"] <= 0.05 * 100_000 + 1e-6


def test_backtest_stop_loss_fills_at_open_on_gap_down():
    px = make_prices(drift=0.0)
    cal = px.loc["2021-01-01":].index
    crash_day = cal[cal.get_loc(pd.Timestamp("2021-03-09")) + 3]
    px.loc[crash_day:, ["open", "high", "low", "close"]] *= 0.5  # overnight -50%
    sig = pd.DataFrame({"ticker": ["ACME"], "signal_date": [pd.Timestamp("2021-03-08")]})
    res = run_backtest(sig, {"ACME": px}, cal, BacktestConfig(), RiskConfig(stop_loss_pct=0.1))
    t = res.trades.iloc[0]
    assert t["exit_reason"] == "stop_loss" and t["exit_date"] == crash_day
    assert t["return"] < -0.45  # gapped through the stop: realistic, not -10%


def test_metrics_summary():
    eq = pd.Series([100.0, 110.0, 99.0, 121.0], index=pd.bdate_range("2021-01-04", periods=4))
    s = metrics.summarize(eq)
    assert s["total_return"] == pytest.approx(0.21)
    assert s["max_drawdown"] == pytest.approx(-0.1)


# --------------------------------------------------------------------------- #
# End-to-end through the CLI (prices pre-seeded, no Alpaca call)
# --------------------------------------------------------------------------- #
def test_cli_end_to_end(sec_zip, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    (data / "sec").mkdir(parents=True)
    sec_zip.rename(data / "sec" / sec_zip.name)
    monkeypatch.setenv("SEC_USER_AGENT", "test test@example.com")

    assert main(["--data-dir", str(data), "fetch-insiders", "--quarters", "2021q1"]) == 0
    assert main(["--data-dir", str(data), "signals"]) == 0

    (data / "prices").mkdir()
    make_prices(drift=0.002).to_csv(data / "prices" / "ACME.csv")
    make_prices(drift=0.0004, seed=9, base=300).to_csv(data / "prices" / "SPY.csv")

    rc = main(["--data-dir", str(data), "backtest", "--start", "2020-09-01",
               "--split", "2021-01-01", "--end", "2021-12-31",
               "--report-dir", str(tmp_path / "reports")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "out-of-sample: strategy" in out and "trades" in out
    trades = pd.read_csv(tmp_path / "reports" / "out_of_sample_trades.csv")
    assert list(trades["ticker"]) == ["ACME"]
