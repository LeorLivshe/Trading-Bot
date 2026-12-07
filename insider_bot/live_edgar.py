"""Daily Form 4 feed straight from EDGAR (the quarterly data sets lag by months).

For each business day:
1. Read the daily form index  Archives/edgar/daily-index/YYYY/QTRn/form.YYYYMMDD.idx
2. Fetch each Form 4 filing's .txt and parse the <ownershipDocument> XML.
Output rows use the same columns as edgar.PURCHASE_COLUMNS so the signal code
works unchanged.
"""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import date

import pandas as pd
import requests

from insider_bot.edgar import PURCHASE_COLUMNS, _PLACEHOLDER_TICKERS, _TICKER_RE

log = logging.getLogger(__name__)

ARCHIVES = "https://www.sec.gov/Archives"
_XML_RE = re.compile(r"<XML>\s*(.*?)\s*</XML>", re.S | re.I)


class EdgarClient:
    def __init__(self, user_agent: str, delay: float = 0.15, session: requests.Session | None = None):
        if not user_agent or "@" not in user_agent:
            raise ValueError("SEC_USER_AGENT must be set and include a contact email")
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self.delay = delay

    def get(self, url: str) -> requests.Response | None:
        """GET with polite pacing. Returns None on 404 (e.g. holiday index)."""
        for attempt in range(4):
            time.sleep(self.delay)
            resp = self.session.get(url, timeout=60)
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 503):
                time.sleep(2 ** attempt * 5)
                continue
            resp.raise_for_status()
            return resp
        resp.raise_for_status()
        return resp


def daily_index_url(d: date) -> str:
    q = (d.month - 1) // 3 + 1
    return f"{ARCHIVES}/edgar/daily-index/{d.year}/QTR{q}/form.{d:%Y%m%d}.idx"


def parse_form_index(text: str, form_type: str = "4") -> list[str]:
    """Return unique filing paths (edgar/data/.../*.txt) for one form type.

    Lines look like:  4   ACME CORP   1234567   20240305   edgar/data/1234567/0001-24-000001.txt
    Company names contain spaces, so parse from both ends.
    """
    paths, seen = [], set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0] != form_type or not parts[-1].startswith("edgar/"):
            continue
        if parts[-1] not in seen:  # filings are listed once per filer
            seen.add(parts[-1])
            paths.append(parts[-1])
    return paths


def _text(node: ET.Element | None, path: str) -> str:
    if node is None:
        return ""
    el = node.find(path)
    return (el.text or "").strip() if el is not None and el.text else ""


def _flag(node: ET.Element | None, path: str) -> bool:
    return _text(node, path).lower() in {"1", "true"}


def parse_form4(filing_text: str, accession: str, filing_date: date) -> list[dict]:
    """Open-market purchases (code P, acquired) from one Form 4 submission."""
    m = _XML_RE.search(filing_text)
    if not m:
        return []
    try:
        root = ET.fromstring(m.group(1))
    except ET.ParseError:
        log.debug("bad XML in %s", accession)
        return []
    if _text(root, "documentType") != "4":
        return []

    ticker = _text(root, "issuer/issuerTradingSymbol").upper()
    if not _TICKER_RE.match(ticker) or ticker in _PLACEHOLDER_TICKERS:
        return []

    owner = root.find("reportingOwner")  # first owner only, as in edgar.py
    rel = owner.find("reportingOwnerRelationship") if owner is not None else None
    relationship = ", ".join(
        label
        for label, tag in [("Director", "isDirector"), ("Officer", "isOfficer"),
                           ("TenPercentOwner", "isTenPercentOwner"), ("Other", "isOther")]
        if _flag(rel, tag)
    )

    rows = []
    for tr in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        if _text(tr, "transactionCoding/transactionCode") != "P":
            continue
        if _text(tr, "transactionAmounts/transactionAcquiredDisposedCode/value") != "A":
            continue
        try:
            shares = float(_text(tr, "transactionAmounts/transactionShares/value"))
            price = float(_text(tr, "transactionAmounts/transactionPricePerShare/value"))
        except ValueError:
            continue
        if shares <= 0 or price <= 0:
            continue
        rows.append(
            {
                "accession": accession,
                "ticker": ticker,
                "issuer_cik": _text(root, "issuer/issuerCik"),
                "issuer_name": _text(root, "issuer/issuerName"),
                "filing_date": pd.Timestamp(filing_date),
                "trade_date": pd.to_datetime(_text(tr, "transactionDate/value"), errors="coerce"),
                "insider_cik": _text(owner, "reportingOwnerId/rptOwnerCik"),
                "insider_name": _text(owner, "reportingOwnerId/rptOwnerName"),
                "relationship": relationship,
                "title": _text(rel, "officerTitle"),
                "shares": shares,
                "price": price,
                "value": shares * price,
            }
        )
    return rows


def fetch_purchases_for_day(client: EdgarClient, d: date) -> pd.DataFrame | None:
    """None if EDGAR has no index for that day (weekend/holiday/not yet posted)."""
    resp = client.get(daily_index_url(d))
    if resp is None:
        return None
    paths = parse_form_index(resp.text)
    log.info("%s: %d Form 4 filings to scan", d, len(paths))
    rows: list[dict] = []
    for i, path in enumerate(paths, 1):
        r = client.get(f"{ARCHIVES}/{path}")
        if r is not None:
            accession = path.rsplit("/", 1)[-1].removesuffix(".txt")
            rows.extend(parse_form4(r.text, accession, d))
        if i % 250 == 0:
            log.info("  scanned %d/%d, %d purchases so far", i, len(paths), len(rows))
    return pd.DataFrame(rows, columns=PURCHASE_COLUMNS)
