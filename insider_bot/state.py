"""Persistent bot state in a local SQLite file (data/state.db)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS processed_days (day TEXT PRIMARY KEY, n_purchases INTEGER, at TEXT);
CREATE TABLE IF NOT EXISTS signals (
    ticker TEXT, signal_date TEXT, status TEXT, reason TEXT, n_insiders INTEGER,
    total_value REAL, at TEXT, PRIMARY KEY (ticker, signal_date));
CREATE TABLE IF NOT EXISTS analyst (
    ticker TEXT, signal_date TEXT, mode TEXT, result_json TEXT, at TEXT,
    PRIMARY KEY (ticker, signal_date));
CREATE TABLE IF NOT EXISTS positions (
    symbol TEXT PRIMARY KEY, status TEXT, order_id TEXT, signal_date TEXT,
    submitted TEXT, entry_date TEXT, qty REAL, limit_price REAL, stop_price REAL,
    analyst_decision TEXT, last_price REAL);
CREATE TABLE IF NOT EXISTS trades (
    symbol TEXT, signal_date TEXT, entry_date TEXT, exit_date TEXT, qty REAL,
    entry_price REAL, exit_price REAL, pnl REAL, ret REAL, exit_reason TEXT,
    analyst_decision TEXT);
CREATE TABLE IF NOT EXISTS equity (day TEXT PRIMARY KEY, equity REAL);
CREATE TABLE IF NOT EXISTS flags (name TEXT PRIMARY KEY, value TEXT, at TEXT);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class State:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self):
        self.db.close()

    def _x(self, sql: str, args=()):
        with self.db:
            return self.db.execute(sql, args)

    def _all(self, sql: str, args=()) -> list[dict]:
        with closing(self.db.execute(sql, args)) as cur:
            return [dict(r) for r in cur.fetchall()]

    # -- EDGAR days ------------------------------------------------------ #
    def last_processed_day(self) -> date | None:
        rows = self._all("SELECT max(day) AS d FROM processed_days")
        return date.fromisoformat(rows[0]["d"]) if rows and rows[0]["d"] else None

    def mark_day(self, d: date, n: int):
        self._x("INSERT OR REPLACE INTO processed_days VALUES (?,?,?)", (d.isoformat(), n, _now()))

    # -- signals & analyst ---------------------------------------------- #
    def seen_signal(self, ticker: str, signal_date: str) -> bool:
        return bool(self._all("SELECT 1 FROM signals WHERE ticker=? AND signal_date=?", (ticker, signal_date)))

    def record_signal(self, ticker, signal_date, status, reason="", n_insiders=0, total_value=0.0):
        self._x("INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?,?)",
                (ticker, signal_date, status, reason, n_insiders, total_value, _now()))

    def record_analyst(self, ticker, signal_date, mode, result_json):
        self._x("INSERT OR REPLACE INTO analyst VALUES (?,?,?,?,?)",
                (ticker, signal_date, mode, result_json, _now()))

    def analyst_calls_on(self, day: str) -> int:
        return self._all("SELECT count(*) AS n FROM analyst WHERE substr(at,1,10)=?", (day,))[0]["n"]

    def analyst_results(self) -> list[dict]:
        rows = self._all("SELECT * FROM analyst")
        for r in rows:
            r["result"] = json.loads(r.pop("result_json"))
        return rows

    # -- positions ------------------------------------------------------- #
    def positions(self, status: str | None = None) -> list[dict]:
        if status:
            return self._all("SELECT * FROM positions WHERE status=?", (status,))
        return self._all("SELECT * FROM positions")

    def add_pending(self, symbol, order_id, signal_date, submitted, qty, limit_price, stop_price, analyst_decision):
        self._x("INSERT OR REPLACE INTO positions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (symbol, "pending", order_id, signal_date, submitted, None, qty,
                 limit_price, stop_price, analyst_decision, limit_price))

    def mark_open(self, symbol, entry_date, qty, last_price):
        self._x("UPDATE positions SET status='open', entry_date=?, qty=?, last_price=? WHERE symbol=?",
                (entry_date, qty, last_price, symbol))

    def update_price(self, symbol, last_price):
        self._x("UPDATE positions SET last_price=? WHERE symbol=?", (last_price, symbol))

    def remove_position(self, symbol):
        self._x("DELETE FROM positions WHERE symbol=?", (symbol,))

    def record_trade(self, pos: dict, exit_date: str, exit_price: float, avg_entry: float, reason: str):
        qty = pos["qty"] or 0
        pnl = (exit_price - avg_entry) * qty
        ret = exit_price / avg_entry - 1 if avg_entry else 0.0
        self._x("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (pos["symbol"], pos["signal_date"], pos["entry_date"], exit_date, qty,
                 avg_entry, exit_price, pnl, ret, reason, pos.get("analyst_decision") or ""))

    def trades(self) -> list[dict]:
        return self._all("SELECT * FROM trades ORDER BY exit_date")

    # -- equity & flags -------------------------------------------------- #
    def record_equity(self, day: str, equity: float):
        self._x("INSERT OR REPLACE INTO equity VALUES (?,?)", (day, equity))

    def clear_equity_history(self):
        self._x("DELETE FROM equity")

    def peak_equity(self) -> float | None:
        return self._all("SELECT max(equity) AS p FROM equity")[0]["p"]

    def set_flag(self, name: str, value: str | None):
        if value is None:
            self._x("DELETE FROM flags WHERE name=?", (name,))
        else:
            self._x("INSERT OR REPLACE INTO flags VALUES (?,?,?)", (name, value, _now()))

    def flag(self, name: str) -> str | None:
        rows = self._all("SELECT value FROM flags WHERE name=?", (name,))
        return rows[0]["value"] if rows else None
