"""Download and parse SEC "Insider Transactions Data Sets" (Forms 3/4/5).

The SEC publishes one ZIP per quarter with tab-separated tables extracted from
every Form 3/4/5 filed that quarter. We only need three of them:

- SUBMISSION.tsv      one row per filing (filing date, issuer, ticker, form type)
- NONDERIV_TRANS.tsv  one row per non-derivative transaction (code, shares, price)
- REPORTINGOWNER.tsv  the insider(s) who filed (name, CIK, relationship)

Docs: https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
"""

from __future__ import annotations

import logging
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

SEC_DATASET_BASE = (
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets"
)
_QUARTER_RE = re.compile(r"^(\d{4})q([1-4])$")
_TICKER_RE = re.compile(r"^[A-Z][A-Z.\-]{0,6}$")
_PLACEHOLDER_TICKERS = {"NONE", "NA", "N/A", "NULL", "NIL", "NOTICKER"}

PURCHASE_COLUMNS = [
    "accession",
    "ticker",
    "issuer_cik",
    "issuer_name",
    "filing_date",
    "trade_date",
    "insider_cik",
    "insider_name",
    "relationship",
    "title",
    "shares",
    "price",
    "value",
]


# --------------------------------------------------------------------------- #
# Quarters & downloading
# --------------------------------------------------------------------------- #
def parse_quarters(spec: str) -> list[str]:
    """'2020q1:2021q2' -> ['2020q1', ..., '2021q2']; 'a,b' -> ['a', 'b']."""
    spec = spec.strip().lower()
    if ":" in spec:
        start, end = (s.strip() for s in spec.split(":", 1))
        sy, sq = _split_quarter(start)
        ey, eq = _split_quarter(end)
        out, y, q = [], sy, sq
        while (y, q) <= (ey, eq):
            out.append(f"{y}q{q}")
            y, q = (y + 1, 1) if q == 4 else (y, q + 1)
        if not out:
            raise ValueError(f"empty quarter range: {spec}")
        return out
    quarters = [s.strip() for s in spec.split(",") if s.strip()]
    for q in quarters:
        _split_quarter(q)
    return quarters


def _split_quarter(q: str) -> tuple[int, int]:
    m = _QUARTER_RE.match(q)
    if not m:
        raise ValueError(f"bad quarter '{q}', expected like 2024q1")
    return int(m.group(1)), int(m.group(2))


def quarter_url(quarter: str) -> str:
    return f"{SEC_DATASET_BASE}/{quarter}_form345.zip"


def download_quarter(
    quarter: str,
    dest_dir: Path,
    user_agent: str,
    session: requests.Session | None = None,
) -> Path:
    """Download one quarterly ZIP (skipped if already cached)."""
    if not user_agent or "@" not in user_agent:
        raise ValueError(
            "SEC_USER_AGENT must be set and include a contact email "
            "(SEC fair-access policy). See .env.example."
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{quarter}_form345.zip"
    if path.exists() and path.stat().st_size > 0:
        log.info("cached %s", path.name)
        return path

    sess = session or requests.Session()
    url = quarter_url(quarter)
    log.info("downloading %s", url)
    resp = sess.get(url, headers={"User-Agent": user_agent}, timeout=300)
    resp.raise_for_status()
    tmp = path.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    time.sleep(0.25)  # stay far below SEC's 10 requests/second limit
    return path


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _read_member(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    member = next(
        (m for m in zf.namelist() if m.upper().rsplit("/", 1)[-1] == name), None
    )
    if member is None:
        raise KeyError(f"{name} not found in {zf.filename}")
    with zf.open(member) as fh:
        df = pd.read_csv(
            fh, sep="\t", dtype=str, quoting=3, on_bad_lines="warn", low_memory=False
        )
    df.columns = [c.strip().upper() for c in df.columns]
    return df


def parse_sec_date(s: pd.Series) -> pd.Series:
    """SEC dates look like '31-MAR-2024'; fall back to generic parsing."""
    out = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    missing = out.isna() & s.notna()
    if missing.any():
        out[missing] = pd.to_datetime(s[missing], errors="coerce", format="mixed")
    return out.dt.normalize()


def extract_purchases(
    submission: pd.DataFrame,
    nonderiv: pd.DataFrame,
    owners: pd.DataFrame,
) -> pd.DataFrame:
    """Return open-market purchases (code P, acquired) from Form 4 filings."""
    sub = submission[submission["DOCUMENT_TYPE"].str.strip() == "4"][
        [
            "ACCESSION_NUMBER",
            "FILING_DATE",
            "ISSUERCIK",
            "ISSUERNAME",
            "ISSUERTRADINGSYMBOL",
        ]
    ]

    tr = nonderiv[
        (nonderiv["TRANS_CODE"].str.strip() == "P")
        & (nonderiv["TRANS_ACQUIRED_DISP_CD"].str.strip() == "A")
    ][["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"]]

    # Joint filings list several owners; keep the first so value isn't double counted.
    own = owners.drop_duplicates("ACCESSION_NUMBER", keep="first")[
        [
            "ACCESSION_NUMBER",
            "RPTOWNERCIK",
            "RPTOWNERNAME",
            "RPTOWNER_RELATIONSHIP",
            "RPTOWNER_TITLE",
        ]
    ]

    df = tr.merge(sub, on="ACCESSION_NUMBER", how="inner").merge(
        own, on="ACCESSION_NUMBER", how="left"
    )

    out = pd.DataFrame(
        {
            "accession": df["ACCESSION_NUMBER"],
            "ticker": df["ISSUERTRADINGSYMBOL"].fillna("").str.strip().str.upper(),
            "issuer_cik": df["ISSUERCIK"],
            "issuer_name": df["ISSUERNAME"],
            "filing_date": parse_sec_date(df["FILING_DATE"]),
            "trade_date": parse_sec_date(df["TRANS_DATE"]),
            "insider_cik": df["RPTOWNERCIK"],
            "insider_name": df["RPTOWNERNAME"],
            "relationship": df["RPTOWNER_RELATIONSHIP"].fillna(""),
            "title": df["RPTOWNER_TITLE"].fillna(""),
            "shares": pd.to_numeric(df["TRANS_SHARES"], errors="coerce"),
            "price": pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce"),
        }
    )
    out["value"] = out["shares"] * out["price"]
    out = out[
        out["ticker"].str.match(_TICKER_RE)
        & ~out["ticker"].isin(_PLACEHOLDER_TICKERS)
        & out["filing_date"].notna()
        & (out["value"] > 0)
    ]
    return out[PURCHASE_COLUMNS].reset_index(drop=True)


def load_purchases_from_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        return extract_purchases(
            _read_member(zf, "SUBMISSION.TSV"),
            _read_member(zf, "NONDERIV_TRANS.TSV"),
            _read_member(zf, "REPORTINGOWNER.TSV"),
        )


def build_purchase_table(zip_paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in zip_paths:
        df = load_purchases_from_zip(p)
        log.info("%s: %d open-market purchases", p.name, len(df))
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=PURCHASE_COLUMNS)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values("filing_date")
        .reset_index(drop=True)
    )
