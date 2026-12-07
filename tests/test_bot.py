"""Offline tests for phases 2-4: config, live EDGAR parsing, analyst, broker gate, daily run."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from insider_bot.analyst import Analyst, AnalystResult, apply_verdict
from insider_bot.broker import Account, BrokerError, Position, make_broker
from insider_bot.config import AnalystConfig, ConfigError, Settings, load_settings
from insider_bot.edgar import PURCHASE_COLUMNS
from insider_bot.live_edgar import daily_index_url, parse_form4, parse_form_index
from insider_bot.state import State
from insider_bot.trader import RunContext, run_daily
from tests.test_pipeline import make_prices

# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def test_repo_config_loads():
    s = load_settings("config.toml")
    assert s.trading.mode == "paper" and s.analyst.mode == "shadow"


def test_config_rejects_typos_and_bad_values(tmp_path):
    bad = tmp_path / "c.toml"
    bad.write_text("[risk]\nmax_postion_pct = 0.05\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_settings(bad)
    bad.write_text('[trading]\nmode = "yolo"\n')
    with pytest.raises(ConfigError, match="must be one of"):
        load_settings(bad)
    bad.write_text("[risk]\nmax_position_pct = 0.9\n")
    with pytest.raises(ConfigError):
        load_settings(bad)
    bad.write_text("[risk]\nmax_positions = 4\n[strategy]\nhold_days = 30\n")
    s = load_settings(bad)
    assert s.risk.max_positions == 4 and s.strategy.hold_days == 30


# --------------------------------------------------------------------------- #
# live EDGAR
# --------------------------------------------------------------------------- #
FORM4 = """<SEC-DOCUMENT>
<XML>
<?xml version="1.0"?>
<ownershipDocument>
  <documentType>4</documentType>
  <issuer><issuerCik>0000001</issuerCik><issuerName>Acme Corp</issuerName>
    <issuerTradingSymbol>acme</issuerTradingSymbol></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>0000100</rptOwnerCik><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>true</isOfficer>
      <officerTitle>CEO</officerTitle></reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2024-03-01</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>1000</value></transactionShares>
        <transactionPricePerShare><value>50.5</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2024-03-01</value></transactionDate>
      <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>500</value></transactionShares>
        <transactionPricePerShare><value>51</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode></transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
</XML>
</SEC-DOCUMENT>"""


def test_parse_form4_purchases_only():
    rows = parse_form4(FORM4, "0001-24-000001", date(2024, 3, 4))
    assert len(rows) == 1
    r = rows[0]
    assert r["ticker"] == "ACME" and r["value"] == 50_500
    assert r["relationship"] == "Director, Officer" and r["title"] == "CEO"
    assert set(r) == set(PURCHASE_COLUMNS)


def test_parse_form_index_dedupes_and_filters():
    idx = """Form Type   Company Name   CIK   Date Filed  File Name
---------------------------------------------------------------
4           ACME CORP                  1   20240304    edgar/data/1/0001-24-000001.txt
4           DOE JANE                   100 20240304    edgar/data/1/0001-24-000001.txt
4/A         OTHER INC                  2   20240304    edgar/data/2/0002-24-000002.txt
8-K         ACME CORP                  1   20240304    edgar/data/1/0001-24-000003.txt
"""
    assert parse_form_index(idx) == ["edgar/data/1/0001-24-000001.txt"]
    assert daily_index_url(date(2024, 5, 2)).endswith("/2024/QTR2/form.20240502.idx")


# --------------------------------------------------------------------------- #
# analyst (fake Anthropic client)
# --------------------------------------------------------------------------- #
class FakeClaude:
    def __init__(self, verdict: dict | None, stop_reason: str = "end_turn"):
        self.verdict, self.stop_reason, self.calls = verdict, stop_reason, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        text = json.dumps(self.verdict) if "output_config" in kw and "format" in kw["output_config"] else "No news found."
        return SimpleNamespace(
            stop_reason=self.stop_reason, model=kw["model"],
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            content=[SimpleNamespace(type="text", text=text)],
        )


SIGNAL = {"ticker": "ACME", "signal_date": pd.Timestamp("2024-03-04"), "n_insiders": 2,
          "total_value": 100_000.0, "issuer_name": "Acme Corp"}


def test_analyst_parses_verdict_and_uses_fallbacks():
    fake = FakeClaude({"decision": "veto", "confidence": 0.8, "size_scale": 0.0,
                       "thesis": "Buys tied to a private placement.", "red_flags": ["placement"]})
    res = Analyst(AnalystConfig(news_search=True), client=fake).review(SIGNAL, "brief")
    assert res.ok and res.decision == "veto" and res.input_tokens == 200
    assert len(fake.calls) == 2  # news search, then verdict
    assert all(c["fallbacks"] == "default" for c in fake.calls)
    assert fake.calls[0]["tools"][0]["type"] == "web_search_20260318"
    assert "No news found." in fake.calls[1]["messages"][0]["content"]


def test_analyst_refusal_and_bad_json_are_errors():
    res = Analyst(AnalystConfig(news_search=False), client=FakeClaude({}, "refusal")).review(SIGNAL, "b")
    assert not res.ok and "declined" in res.error
    res = Analyst(AnalystConfig(news_search=False), client=FakeClaude({"decision": "buy!"})).review(SIGNAL, "b")
    assert not res.ok and "invalid verdict" in res.error


def test_apply_verdict_modes():
    veto = AnalystResult("X", "2024-01-01", ok=True, decision="veto", confidence=0.9, size_scale=0)
    approve = AnalystResult("X", "2024-01-01", ok=True, decision="approve", confidence=0.6, size_scale=3.0)
    err = AnalystResult("X", "2024-01-01", ok=False, error="boom")
    assert apply_verdict(veto, AnalystConfig(mode="shadow")) == (True, 1.0, "")
    assert apply_verdict(veto, AnalystConfig(mode="enforce"))[2] == "analyst_veto"
    assert apply_verdict(err, AnalystConfig(mode="enforce"))[2] == "analyst_error"
    assert apply_verdict(approve, AnalystConfig(mode="enforce")) == (True, 1.0, "")  # never > 1
    assert apply_verdict(approve, AnalystConfig(mode="enforce", min_confidence_to_trade=0.7))[0] is False


# --------------------------------------------------------------------------- #
# broker gate
# --------------------------------------------------------------------------- #
def test_live_mode_requires_explicit_confirmation():
    with pytest.raises(BrokerError, match="live mode refused"):
        make_broker("live", env={"ALPACA_LIVE_API_KEY": "k", "ALPACA_LIVE_SECRET_KEY": "s"})
    with pytest.raises(BrokerError, match="needs ALPACA_LIVE_API_KEY"):
        make_broker("live", env={"ALPACA_LIVE_CONFIRM": "I-ACCEPT-THE-RISK"})
    with pytest.raises(BrokerError, match="paper mode needs"):
        make_broker("paper", env={})
    assert make_broker("dry_run").account().equity == 100_000


# --------------------------------------------------------------------------- #
# daily run, end to end with a fake broker
# --------------------------------------------------------------------------- #
class FakeBroker:
    def __init__(self, equity=100_000.0, last_equity=None):
        self.acct = Account(equity, equity, last_equity or equity)
        self.held: dict[str, Position] = {}
        self.orders, self.closed, self.cancelled = [], [], []
        self.closed_all = False

    def account(self):
        return self.acct

    def positions(self):
        return dict(self.held)

    def buy_with_stop(self, symbol, qty, limit_price, stop_price):
        self.orders.append((symbol, qty, limit_price, stop_price))
        return f"oid-{symbol}"

    def cancel(self, oid):
        self.cancelled.append(oid)

    def close(self, symbol):
        self.closed.append(symbol)
        self.held.pop(symbol, None)

    def close_all(self):
        self.closed_all = True
        self.held.clear()


def _purchases(day: date, ticker="ACME") -> pd.DataFrame:
    return pd.DataFrame([
        {"accession": f"{ticker}{i}", "ticker": ticker, "issuer_cik": "1", "issuer_name": f"{ticker} Inc",
         "filing_date": pd.Timestamp(day), "trade_date": pd.Timestamp(day), "insider_cik": str(100 + i),
         "insider_name": f"Insider {i}", "relationship": "Director", "title": "",
         "shares": 2000.0, "price": 30.0, "value": 60_000.0}
        for i in range(2)
    ], columns=PURCHASE_COLUMNS)


def _ctx(tmp_path, broker, analyst=None, today=date(2021, 3, 10), settings=None, filings=None):
    s = settings or Settings()
    s.edgar.max_backfill_days = 3
    filings = filings if filings is not None else {date(2021, 3, 9): _purchases(date(2021, 3, 9))}
    px = {"ACME": make_prices(drift=0.002, end="2021-03-09", base=30)}
    return RunContext(
        settings=s, broker=broker, state=State(tmp_path / "state.db"),
        data_dir=tmp_path / "data", report_dir=tmp_path / "reports", today=today,
        fetch_day=lambda d: filings.get(d, pd.DataFrame(columns=PURCHASE_COLUMNS)),
        fetch_prices=lambda syms, t: {k: v for k, v in px.items() if k in syms},
        analyst=analyst, stop_file=tmp_path / "STOP",
    )


def test_daily_run_places_order_with_stop_and_respects_caps(tmp_path):
    br = FakeBroker()
    ctx = _ctx(tmp_path, br)
    rep = run_daily(ctx)
    assert len(br.orders) == 1
    sym, qty, limit, stop = br.orders[0]
    assert sym == "ACME" and qty * limit <= 5_000 + 1e-6  # $5k absolute cap
    assert stop == pytest.approx(limit * 0.9)
    assert ctx.state.positions("pending")[0]["symbol"] == "ACME"
    assert (tmp_path / "reports" / "2021-03-10.md").exists()
    # running again the same day must not re-order the same signal
    run_daily(ctx)
    assert len(br.orders) == 1
    assert rep.entries[0]["ticker"] == "ACME"


def test_fill_then_time_exit_records_trade(tmp_path):
    br = FakeBroker()
    s = Settings()
    s.strategy.hold_days = 5
    ctx = _ctx(tmp_path, br, settings=s)
    run_daily(ctx)
    br.held["ACME"] = Position("ACME", 100, 30.0, 33.0)  # order filled
    ctx.today = date(2021, 3, 11)
    run_daily(ctx)
    assert ctx.state.positions("open")[0]["symbol"] == "ACME"
    ctx.today = date(2021, 3, 19)  # 7 trading days after entry
    run_daily(ctx)
    assert br.closed == ["ACME"]
    t = ctx.state.trades()[0]
    assert t["exit_reason"] == "time_exit" and t["ret"] == pytest.approx(0.1)


def test_stop_out_detected_on_sync(tmp_path):
    br = FakeBroker()
    ctx = _ctx(tmp_path, br)
    run_daily(ctx)
    br.held["ACME"] = Position("ACME", 100, 30.0, 30.0)
    ctx.today = date(2021, 3, 11)
    run_daily(ctx)
    br.held.clear()  # the GTC stop sold it
    ctx.today = date(2021, 3, 12)
    run_daily(ctx)
    assert ctx.state.trades()[0]["exit_reason"] == "stop_or_manual"
    assert not ctx.state.positions()


def test_kill_switch_flattens_and_blocks(tmp_path):
    br = FakeBroker()
    ctx = _ctx(tmp_path, br, filings={})
    run_daily(ctx)  # records peak equity 100k
    br.acct = Account(80_000, 80_000, 82_000)  # -20% from peak
    ctx.today = date(2021, 3, 11)
    ctx.fetch_day = lambda d: _purchases(d) if d == date(2021, 3, 10) else None
    rep = run_daily(ctx)
    assert br.closed_all and ctx.state.flag("killed")
    assert not br.orders  # signal found but entries blocked
    assert any("KILL SWITCH" in n for n in rep.notes)


def test_stop_file_pauses_entries(tmp_path):
    br = FakeBroker()
    ctx = _ctx(tmp_path, br)
    (tmp_path / "STOP").write_text("")
    run_daily(ctx)
    assert not br.orders
    assert ctx.state._all("SELECT reason FROM signals")[0]["reason"] == "entries_paused"


def test_enforce_mode_veto_blocks_but_shadow_does_not(tmp_path):
    veto = {"decision": "veto", "confidence": 0.9, "size_scale": 0.0, "thesis": "t", "red_flags": []}
    for mode, expected_orders in [("shadow", 1), ("enforce", 0)]:
        s = Settings()
        s.analyst.mode, s.analyst.news_search = mode, False
        br = FakeBroker()
        d = tmp_path / mode
        d.mkdir()
        ctx = _ctx(d, br, analyst=Analyst(s.analyst, client=FakeClaude(veto)), settings=s)
        run_daily(ctx)
        assert len(br.orders) == expected_orders, mode
        assert len(ctx.state.analyst_results()) == 1
