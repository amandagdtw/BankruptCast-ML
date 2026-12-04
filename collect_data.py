#!/usr/bin/env python3
"""
collect_data.py
STAT/DSAI 6060 final project -- data collection
"Predicting Corporate Bankruptcy from Public Financial, Market, and Macroeconomic Data"

Downloads raw data from free public sources and saves it under data/raw/:

  step         source                                   output
  ----------   --------------------------------------   ---------------------------------
  sec-frames   SEC EDGAR XBRL "frames" API              xbrl_facts_long.csv.gz
  labels       SEC EDGAR full-text search (8-K 1.03)    bankruptcy_8k_item103.csv
  firms        SEC EDGAR submissions API                firm_info.csv, ticker_map.csv
  prices       Yahoo Finance (yfinance)                 prices_daily.parquet
  fred         FRED (St. Louis Fed), no API key needed  fred_macro_long.csv

Usage
-----
  pip install -r requirements.txt

  # The SEC requires every request to identify you with a name and e-mail:
  python collect_data.py all --user-agent "Your Name your.email@usu.edu"

  # Or run steps one at a time (same order as "all"):
  python collect_data.py sec-frames --user-agent "Your Name your.email@usu.edu"
  python collect_data.py labels     --user-agent "..."
  python collect_data.py firms      --user-agent "..."
  python collect_data.py prices     --user-agent "..."
  python collect_data.py fred

  # Quick trial run on a small sample first:
  python collect_data.py firms  --user-agent "..." --max-firms 100
  python collect_data.py prices --user-agent "..." --max-firms 100

You can also set the environment variable SEC_USER_AGENT instead of passing
--user-agent. In Jupyter:  !python collect_data.py all --user-agent "..."

Every SEC response is cached on disk (data/raw/...), so if a step is
interrupted, just run it again and it resumes where it stopped.
Approximate run times: sec-frames 3-5 min, labels 2-5 min, firms 30-60 min
(one request per company), prices 20-40 min, fred < 1 min.

Note: the raw data are deliberately left un-cleaned. The XBRL tag mapping,
fiscal-year alignment, CIK-ticker matching, and label construction are done
in the wrangling step of the project.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
START_YEAR = 2009          # first fiscal year of financial data (XBRL is mandatory from ~2009-2011)
END_YEAR = 2025            # last fiscal year of financial data
PRICE_START = "2008-01-01" # one extra year of prices for lagged market features
PRICE_END = "2026-12-31"
MACRO_START = "2007-01-01"
DATA_DIR = Path("data/raw")

SEC_PAUSE = 0.12           # seconds between SEC requests (SEC fair-access limit is 10/second)
YF_BATCH_SIZE = 50         # tickers per yfinance request
YF_PAUSE = 1.5             # seconds between yfinance batches

# XBRL items to download: (taxonomy, tag, unit, kind)
#   kind "I" = instant (balance-sheet value at a date)
#   kind "D" = duration (income-statement / cash-flow value over a fiscal year)
# Several tags are alternative names for the same concept (e.g. three revenue
# tags); the wrangling step chooses one per firm-year.
XBRL_TAGS = [
    # ---- balance sheet (instant) ----
    ("us-gaap", "Assets", "USD", "I"),
    ("us-gaap", "AssetsCurrent", "USD", "I"),
    ("us-gaap", "Liabilities", "USD", "I"),
    ("us-gaap", "LiabilitiesCurrent", "USD", "I"),
    ("us-gaap", "LiabilitiesAndStockholdersEquity", "USD", "I"),
    ("us-gaap", "StockholdersEquity", "USD", "I"),
    ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "USD", "I"),
    ("us-gaap", "RetainedEarningsAccumulatedDeficit", "USD", "I"),
    ("us-gaap", "CashAndCashEquivalentsAtCarryingValue", "USD", "I"),
    ("us-gaap", "LongTermDebt", "USD", "I"),
    ("us-gaap", "LongTermDebtNoncurrent", "USD", "I"),
    ("us-gaap", "LongTermDebtCurrent", "USD", "I"),
    ("us-gaap", "DebtCurrent", "USD", "I"),
    ("us-gaap", "CommonStockSharesOutstanding", "shares", "I"),
    # ---- market value from the 10-K cover page (available even without a ticker) ----
    ("dei", "EntityPublicFloat", "USD", "I"),
    # ---- income statement and cash flow (annual duration) ----
    ("us-gaap", "Revenues", "USD", "D"),
    ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD", "D"),
    ("us-gaap", "SalesRevenueNet", "USD", "D"),
    ("us-gaap", "NetIncomeLoss", "USD", "D"),
    ("us-gaap", "OperatingIncomeLoss", "USD", "D"),
    ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest", "USD", "D"),
    ("us-gaap", "InterestExpense", "USD", "D"),
    ("us-gaap", "DepreciationDepletionAndAmortization", "USD", "D"),
    ("us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD", "D"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic", "shares", "D"),
]

# FRED series (id: description). Frequencies differ; aggregation happens in wrangling.
FRED_SERIES = {
    "BAA": "Moody's Seasoned Baa Corporate Bond Yield (monthly, %)",
    "AAA": "Moody's Seasoned Aaa Corporate Bond Yield (monthly, %)",
    "BAA10Y": "Baa Corporate Yield minus 10-Year Treasury (daily, %)",
    "T10Y2Y": "10-Year minus 2-Year Treasury Spread (daily, %)",
    "T10Y3M": "10-Year minus 3-Month Treasury Spread (daily, %)",
    "FEDFUNDS": "Effective Federal Funds Rate (monthly, %)",
    "UNRATE": "Unemployment Rate (monthly, %)",
    "INDPRO": "Industrial Production Index (monthly)",
    "CPIAUCSL": "Consumer Price Index, All Urban (monthly)",
    "GDPC1": "Real GDP (quarterly, billions of chained 2017 $)",
    "VIXCLS": "CBOE Volatility Index VIX (daily)",
    "NFCI": "Chicago Fed National Financial Conditions Index (weekly)",
    "USREC": "NBER Recession Indicator (monthly, 0/1)",
}

EFTS_URL = "https://efts.sec.gov/LATEST/search-index"    # EDGAR full-text search
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{tax}/{tag}/{unit}/{period}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------
# SEC HTTP helper: polite rate limiting, retries, and on-disk caching
# ----------------------------------------------------------------------------
class SECClient:
    def __init__(self, user_agent: str):
        if not user_agent or "@" not in user_agent:
            sys.exit(
                "The SEC requires a User-Agent with your name and e-mail.\n"
                'Run with --user-agent "Your Name your.email@usu.edu" '
                "or set the SEC_USER_AGENT environment variable."
            )
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        retry = Retry(total=5, backoff_factor=1.0,
                      status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
        self.s.mount("https://", HTTPAdapter(max_retries=retry))
        self._last = 0.0

    def get_json(self, url: str, cache: Path, params: dict | None = None, keep=None):
        """Return parsed JSON (or None if the SEC answers 404).

        The result is cached at `cache`; `keep` optionally shrinks the JSON
        before caching (used for the large submissions files).
        """
        if cache.exists():
            txt = cache.read_text()
            return None if txt == "null" else json.loads(txt)
        wait = SEC_PAUSE - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        # Wait out short internet drops (Wi-Fi reconnecting, laptop waking up)
        for attempt in range(30):
            try:
                r = self.s.get(url, params=params, timeout=60)
                break
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt == 29:
                    raise
                log(f"network problem ({type(e).__name__}); retrying in 30 s "
                    f"[{attempt + 1}/30] -- progress so far is saved")
                time.sleep(30)
        self._last = time.time()
        if r.status_code == 403:
            raise RuntimeError("SEC returned 403 Forbidden. Check your --user-agent "
                               "(name + e-mail) and increase SEC_PAUSE.")
        if r.status_code == 404:
            data = None
        else:
            r.raise_for_status()
            data = r.json()
            if keep is not None:
                data = keep(data)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
        return data


# ----------------------------------------------------------------------------
# Step 1: financial statement data (XBRL frames)
# ----------------------------------------------------------------------------
def frame_periods(kind: str, year: int) -> list[str]:
    # Balance-sheet items: all four quarter-ends, so each firm's fiscal-year-end
    # balance sheet is available whatever month its fiscal year ends.
    if kind == "I":
        return [f"CY{year}Q{q}I" for q in (1, 2, 3, 4)]
    return [f"CY{year}"]  # annual (~365-day) income-statement / cash-flow values


def collect_sec_frames(sec: SECClient) -> None:
    """One request per (tag, period); each returns that item for every filer."""
    cache_dir = DATA_DIR / "sec_frames"
    jobs = [(tax, tag, unit, period)
            for tax, tag, unit, kind in XBRL_TAGS
            for year in range(START_YEAR, END_YEAR + 1)
            for period in frame_periods(kind, year)]
    log(f"[sec-frames] {len(jobs)} requests")
    parts = []
    for i, (tax, tag, unit, period) in enumerate(jobs, 1):
        url = FRAMES_URL.format(tax=tax, tag=tag, unit=unit, period=period)
        data = sec.get_json(url, cache_dir / f"{tag}_{unit}_{period}.json")
        if data and data.get("data"):
            df = pd.DataFrame(data["data"])
            df["taxonomy"], df["tag"], df["unit"], df["frame"] = tax, tag, unit, period
            parts.append(df)
        if i % 100 == 0 or i == len(jobs):
            log(f"[sec-frames] {i}/{len(jobs)} done")

    facts = pd.concat(parts, ignore_index=True)
    facts = facts.rename(columns={"entityName": "entity_name"})
    if "start" not in facts.columns:
        facts["start"] = pd.NA
    cols = ["cik", "entity_name", "taxonomy", "tag", "unit", "frame",
            "start", "end", "val", "accn", "loc"]
    facts = facts[[c for c in cols if c in facts.columns]]
    out = DATA_DIR / "xbrl_facts_long.csv.gz"
    facts.to_csv(out, index=False)
    log(f"[sec-frames] saved {len(facts):,} facts for {facts['cik'].nunique():,} companies -> {out}")


# ----------------------------------------------------------------------------
# Step 2: bankruptcy labels (8-K Item 1.03 "Bankruptcy or Receivership")
# ----------------------------------------------------------------------------
_DISPLAY_RE = re.compile(r"^(?P<name>.*?)\s*(?:\((?P<tickers>[^()]*)\)\s*)?\(CIK\s*(?P<cik>\d+)\)\s*$")


def parse_display_name(s: str) -> tuple[str, str]:
    """'ACME CORP  (ACME, ACMEW)  (CIK 0000012345)' -> ('ACME CORP', 'ACME, ACMEW')."""
    m = _DISPLAY_RE.match(s or "")
    if not m:
        return (s or "").strip(), ""
    return m.group("name").strip(), (m.group("tickers") or "").strip()


def quarters_to_search() -> list[tuple[int, int, str, str]]:
    # Labels run one year past END_YEAR (bankruptcy in the 12 months after the
    # last financial statements), but not into the future.
    today = pd.Timestamp(date.today())
    out = []
    for year in range(START_YEAR, END_YEAR + 2):
        for q in (1, 2, 3, 4):
            start = pd.Timestamp(year, 3 * q - 2, 1)
            if start > today:
                return out
            end = pd.Timestamp(year, 3 * q, 1) + pd.offsets.MonthEnd(0)
            out.append((year, q, start.strftime("%Y-%m-%d"), min(end, today).strftime("%Y-%m-%d")))
    return out


def collect_bankruptcy_labels(sec: SECClient) -> None:
    """Search 8-K filings mentioning "Item 1.03", one calendar quarter at a time
    (full-text search returns at most 10,000 hits per query)."""
    cache_dir = DATA_DIR / "edgar_fts"
    rows = []
    for year, q, startdt, enddt in quarters_to_search():
        frm, total, relation = 0, 0, "eq"
        while True:
            params = {"q": '"Item 1.03"', "forms": "8-K", "dateRange": "custom",
                      "startdt": startdt, "enddt": enddt, "from": frm}
            data = sec.get_json(EFTS_URL, cache_dir / f"{year}Q{q}_{frm:05d}.json", params=params) or {}
            hits_obj = data.get("hits", {})
            total = hits_obj.get("total", {}).get("value", 0)
            relation = hits_obj.get("total", {}).get("relation", "eq")
            page = hits_obj.get("hits", [])
            for h in page:
                src = h.get("_source", {})
                rows.append({
                    "accession": src.get("adsh") or h.get("_id", "").split(":")[0],
                    "file_date": src.get("file_date"),
                    "form": src.get("form") or (src.get("root_forms") or [""])[0],
                    "items": ",".join(src.get("items") or []),
                    "ciks": src.get("ciks") or [],
                    "display_names": src.get("display_names") or [],
                    "sics": src.get("sics") or [],
                })
            frm += len(page)
            if not page or frm >= total or frm >= 10_000:
                break
        if relation == "gte" or total >= 10_000:
            log(f"[labels] WARNING {year}Q{q}: >=10,000 hits, results truncated; split the quarter into months")
        log(f"[labels] {year}Q{q}: {total} matching documents")

    raw = pd.DataFrame(rows)
    if raw.empty:
        sys.exit("[labels] no results returned -- check your connection / user agent")
    # One filing has several documents (main 8-K + exhibits) -> keep one row per filing
    raw = raw.drop_duplicates("accession")
    # Keep filings that report Item 1.03 (the text search also matches filings
    # that merely mention "Item 1.03"; the items field tells them apart)
    raw["has_item_103"] = raw["items"].str.split(",").apply(lambda x: "1.03" in x)
    raw = raw[raw["has_item_103"] | (raw["items"] == "")]

    # One row per (filing, company): a filing can list several co-registrants
    out_rows = []
    for _, r in raw.iterrows():
        names = r["display_names"]
        sics = r["sics"]
        for k, cik in enumerate(r["ciks"]):
            name, tickers = parse_display_name(names[k] if k < len(names) else "")
            out_rows.append({
                "cik": int(cik),
                "company_name": name,
                "tickers_at_filing": tickers,
                "sic": sics[k] if k < len(sics) else (sics[0] if len(sics) == 1 else ""),
                "file_date": r["file_date"],
                "form": r["form"],
                "items": r["items"],
                "items_confirmed": r["has_item_103"],
                "accession": r["accession"],
            })
    labels = pd.DataFrame(out_rows).sort_values(["file_date", "cik"])
    out = DATA_DIR / "bankruptcy_8k_item103.csv"
    labels.to_csv(out, index=False)
    log(f"[labels] saved {len(labels):,} rows ({labels['cik'].nunique():,} companies) -> {out}")


# ----------------------------------------------------------------------------
# Step 3: firm information (industry, tickers) from the submissions API
# ----------------------------------------------------------------------------
def _submission_summary(d: dict) -> dict:
    """Keep only company-level fields (the full file lists every filing)."""
    return {
        "cik": int(d.get("cik", 0)),
        "name": d.get("name"),
        "entity_type": d.get("entityType"),
        "sic": d.get("sic"),
        "sic_description": d.get("sicDescription"),
        "tickers": ";".join(t for t in (d.get("tickers") or []) if t),
        "exchanges": ";".join(e for e in (d.get("exchanges") or []) if e),
        "state_of_incorporation": d.get("stateOfIncorporation"),
        "fiscal_year_end": d.get("fiscalYearEnd"),
        "former_names": ";".join(f.get("name", "") for f in (d.get("formerNames") or [])),
    }


def company_universe(max_firms: int | None) -> list[int]:
    """CIKs to cover: bankrupt firms first, then every firm with XBRL data."""
    facts_file = DATA_DIR / "xbrl_facts_long.csv.gz"
    labels_file = DATA_DIR / "bankruptcy_8k_item103.csv"
    if not facts_file.exists() or not labels_file.exists():
        sys.exit("Run the 'sec-frames' and 'labels' steps first.")
    bk = pd.read_csv(labels_file, usecols=["cik"])["cik"].astype(int).unique().tolist()
    fin = pd.read_csv(facts_file, usecols=["cik"])["cik"].astype(int).unique().tolist()
    fin_set = set(fin)
    # Bankrupt firms that also have financial data come first (they are the rare class)
    ordered = [c for c in bk if c in fin_set] + sorted(fin_set - set(bk)) + [c for c in bk if c not in fin_set]
    ordered = list(dict.fromkeys(ordered))
    return ordered[:max_firms] if max_firms else ordered


def collect_firm_info(sec: SECClient, max_firms: int | None) -> None:
    ciks = company_universe(max_firms)
    cache_dir = DATA_DIR / "submissions"
    log(f"[firms] {len(ciks):,} companies (cached ones are skipped)")
    rows = []
    for i, cik in enumerate(ciks, 1):
        d = sec.get_json(SUBMISSIONS_URL.format(cik=cik), cache_dir / f"CIK{cik:010d}.json",
                         keep=_submission_summary)
        if d:
            rows.append(d)
        if i % 250 == 0 or i == len(ciks):
            log(f"[firms] {i:,}/{len(ciks):,}")
    firms = pd.DataFrame(rows)
    firms.to_csv(DATA_DIR / "firm_info.csv", index=False)

    # Current SEC ticker list (only firms still filing today)
    cur = sec.get_json(TICKERS_URL, DATA_DIR / "company_tickers.json") or {}
    cur = pd.DataFrame(cur.values()).rename(columns={"cik_str": "cik"})

    # Ticker <-> CIK map from three sources
    maps = [cur[["cik", "ticker"]].assign(source="sec_company_tickers")]
    t = firms[["cik", "tickers"]].assign(ticker=firms["tickers"].str.split(";")).explode("ticker")
    maps.append(t[["cik", "ticker"]].assign(source="submissions"))
    lab = pd.read_csv(DATA_DIR / "bankruptcy_8k_item103.csv", usecols=["cik", "tickers_at_filing"],
                      dtype={"tickers_at_filing": str}, keep_default_na=False)
    lab = lab.assign(ticker=lab["tickers_at_filing"].str.split(",")).explode("ticker")
    maps.append(lab[["cik", "ticker"]].assign(source="8k_filing"))
    tmap = pd.concat(maps, ignore_index=True).dropna(subset=["ticker"])
    tmap["ticker"] = tmap["ticker"].astype(str).str.strip().str.upper()
    tmap = tmap[(tmap["ticker"] != "") & tmap["cik"].isin(set(ciks))]
    tmap = (tmap.groupby(["cik", "ticker"])["source"]
                .agg(lambda s: ";".join(sorted(set(s)))).reset_index())
    tmap.to_csv(DATA_DIR / "ticker_map.csv", index=False)
    log(f"[firms] saved firm_info.csv ({len(firms):,} firms) and "
        f"ticker_map.csv ({len(tmap):,} ticker-CIK pairs)")


# ----------------------------------------------------------------------------
# Step 4: stock prices (yfinance)
# ----------------------------------------------------------------------------
def _yf_to_long(df: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Convert yfinance's wide (ticker x field) output to long format."""
    cols = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    if not isinstance(df.columns, pd.MultiIndex):
        df = pd.concat({symbols[0]: df}, axis=1)
    # Make sure the ticker is the outer column level
    if not set(df.columns.get_level_values(0)) & set(symbols):
        df = df.swaplevel(0, 1, axis=1)
    parts = []
    for sym in df.columns.get_level_values(0).unique():
        sub = df[sym].dropna(how="all")
        if sub.empty:
            continue
        sub = sub.rename(columns=lambda c: str(c).lower().replace(" ", "_"))
        sub.index.name = "date"
        sub = sub.reset_index()
        sub["symbol"] = sym
        parts.append(sub[[c for c in cols if c in sub.columns]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def collect_prices(max_firms: int | None) -> None:
    import yfinance as yf

    tmap_file = DATA_DIR / "ticker_map.csv"
    if not tmap_file.exists():
        sys.exit("Run the 'firms' step first.")
    # keep_default_na=False: real tickers such as "NA" or "NAN" must not become NaN
    tmap = pd.read_csv(tmap_file, dtype={"ticker": str}, keep_default_na=False)
    tmap = tmap[tmap["ticker"].str.strip() != ""]
    if max_firms:
        tmap = tmap[tmap["cik"].isin(tmap["cik"].drop_duplicates().head(max_firms))]
    # Yahoo uses '-' for share classes: BRK.B -> BRK-B
    symbols = sorted(set(tmap["ticker"].str.replace(".", "-", regex=False)))
    batches = [symbols[i:i + YF_BATCH_SIZE] for i in range(0, len(symbols), YF_BATCH_SIZE)]
    price_dir = DATA_DIR / "prices"
    price_dir.mkdir(parents=True, exist_ok=True)
    log(f"[prices] {len(symbols):,} symbols in {len(batches)} batches")

    for b, batch in enumerate(batches):
        path = price_dir / f"batch_{batch[0]}_{batch[-1]}.parquet"
        if path.exists():
            continue
        try:
            raw = yf.download(batch, start=PRICE_START, end=PRICE_END, auto_adjust=False,
                              actions=False, group_by="ticker", threads=True, progress=False)
        except Exception as e:  # network hiccup or Yahoo rate limit: skip, re-run later
            log(f"[prices] batch {b} failed ({e}); re-run the step later to retry")
            time.sleep(10)
            continue
        _yf_to_long(raw, batch).to_parquet(path, index=False)
        if (b + 1) % 10 == 0 or b + 1 == len(batches):
            log(f"[prices] {b + 1}/{len(batches)} batches")
        time.sleep(YF_PAUSE)

    files = sorted(price_dir.glob("batch_*.parquet"))
    prices = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    prices = prices.drop_duplicates(["symbol", "date"])
    prices.to_parquet(DATA_DIR / "prices_daily.parquet", index=False)
    found = prices["symbol"].nunique()
    log(f"[prices] saved {len(prices):,} rows; data found for {found:,} of {len(symbols):,} symbols "
        f"-> {DATA_DIR / 'prices_daily.parquet'}")


# ----------------------------------------------------------------------------
# Step 5: macroeconomic data (FRED)
# ----------------------------------------------------------------------------
def collect_fred() -> None:
    parts = []
    s = requests.Session()
    for sid, desc in FRED_SERIES.items():
        r = s.get(FRED_URL, params={"id": sid, "cosd": MACRO_START}, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["date", "value"]            # header is DATE/observation_date + series id
        df["value"] = pd.to_numeric(df["value"], errors="coerce")   # '.' marks missing
        df["series"] = sid
        parts.append(df)
        log(f"[fred] {sid}: {len(df):,} observations")
        time.sleep(0.5)
    macro = pd.concat(parts, ignore_index=True)[["date", "series", "value"]]
    macro.to_csv(DATA_DIR / "fred_macro_long.csv", index=False)
    pd.DataFrame(FRED_SERIES.items(), columns=["series", "description"]).to_csv(
        DATA_DIR / "fred_series_info.csv", index=False)
    log(f"[fred] saved {len(macro):,} rows -> {DATA_DIR / 'fred_macro_long.csv'}")


# ----------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Download raw data for the bankruptcy prediction project.")
    p.add_argument("step", choices=["all", "sec-frames", "labels", "firms", "prices", "fred"])
    p.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT", ""),
                   help='"Your Name your.email@usu.edu" (required by the SEC)')
    p.add_argument("--max-firms", type=int, default=None,
                   help="limit the firms / prices steps to the first N companies (for testing)")
    args = p.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    steps = ["sec-frames", "labels", "firms", "prices", "fred"] if args.step == "all" else [args.step]
    sec = SECClient(args.user_agent) if set(steps) & {"sec-frames", "labels", "firms"} else None

    for step in steps:
        if step == "sec-frames":
            collect_sec_frames(sec)
        elif step == "labels":
            collect_bankruptcy_labels(sec)
        elif step == "firms":
            collect_firm_info(sec, args.max_firms)
        elif step == "prices":
            collect_prices(args.max_firms)
        elif step == "fred":
            collect_fred()
    log("done")


if __name__ == "__main__":
    main()
