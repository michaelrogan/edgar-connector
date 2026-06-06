"""
EDGAR MCP Connector
===================
A Model Context Protocol server that exposes SEC EDGAR (filings, full-text
search, and XBRL fundamentals) to Claude. Built to feed the data inputs your
project frameworks rely on:

  * full_text_search  -> SURGE UW-3 (S-3 / ATM / 424B shelf language),
                         ThirdWave vendor-contract scans, IPO Alpha CFIUS /
                         foreign-concentration phrase hunts
  * company_filings   -> SURGE UW-5 (Form 4 insider sales), Structural Growth
                         8-K / Form 10 corporate events, Pre-IPO & IPO Alpha
                         S-1 / 424B4, Income 13F accumulation
  * xbrl_concept      -> Income coverage (EPS/FCF), Structural Growth margin
                         trough (S3/S8), ThirdWave SG&A cost-structure trend
  * company_facts     -> bulk fundamentals pull for one issuer
  * xbrl_frames       -> cross-company screening on one concept/period
  * lookup_cik        -> ticker / name -> CIK resolver (all tools accept a
                         ticker OR a CIK)

SEC constraints honored (per the framework data blueprint, SRC-EDGAR):
  * No API key required.
  * Hard rate limit of 10 requests/second -> a token-bucket limiter keeps the
    server well under it (default ~8/s).
  * SEC fair-access policy REQUIRES a descriptive User-Agent carrying a real
    contact. Set it via the SEC_EDGAR_USER_AGENT env var, e.g.:
        export SEC_EDGAR_USER_AGENT="Jane Doe jane@example.com"
    Requests without a valid contact UA can be throttled or blocked by SEC.

Transports:
  * stdio (default)     -> for local testing in Claude Desktop.
  * streamable-http     -> for a publicly hosted URL that a claude.ai project
                           can add as a custom connector. Select with
                           MCP_TRANSPORT=http (PORT, default 8000; HOST default
                           0.0.0.0). The MCP endpoint is served at /mcp.

Hosting note (DNS-rebinding protection):
  Recent MCP SDK versions validate the inbound Host header and reject anything
  not on an allowlist that defaults to localhost only. Behind a proxy like
  Render, the real domain in the Host header is rejected with HTTP 421
  "Invalid Host header". We construct FastMCP with explicit TransportSecurity
  settings so the deployed hostname is accepted. Override the host via the
  MCP_ALLOWED_HOST env var if the public domain changes.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
USER_AGENT = os.environ.get("SEC_EDGAR_USER_AGENT", "").strip()
# SEC blocks/limits requests without a real contact. Fail loud, not silent.
if not USER_AGENT or "@" not in USER_AGENT:
    # We don't crash on import (so Claude Desktop can still launch the process
    # and surface the error), but every request will raise a clear message.
    USER_AGENT = USER_AGENT or "MISSING"

MAX_RPS = float(os.environ.get("SEC_EDGAR_MAX_RPS", "8"))  # stay under SEC's 10/s
EFTS = "https://efts.sec.gov/LATEST/search-index"  # full-text search backend
DATA = "https://data.sec.gov"                      # submissions + XBRL
WWW = "https://www.sec.gov"                         # static files + archives

# Hostname the public deployment is served from. Defaults to the Render domain
# but can be overridden with the MCP_ALLOWED_HOST env var.
_ALLOWED_HOST = os.environ.get("MCP_ALLOWED_HOST", "edgar-connector.onrender.com")

mcp = FastMCP(
    "sec-edgar",
    transport_security=TransportSecuritySettings(
        allowed_hosts=[_ALLOWED_HOST, f"{_ALLOWED_HOST}:443"],
        allowed_origins=[f"https://{_ALLOWED_HOST}"],
    ),
)


# ----------------------------------------------------------------------------
# Rate-limited HTTP layer
# ----------------------------------------------------------------------------
class _RateLimiter:
    """Simple async token bucket: never exceed MAX_RPS requests per second."""

    def __init__(self, rps: float) -> None:
        self._min_interval = 1.0 / rps
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delta = now - self._last
            if delta < self._min_interval:
                await asyncio.sleep(self._min_interval - delta)
            self._last = time.monotonic()


_limiter = _RateLimiter(MAX_RPS)
_ticker_cache: dict[str, str] = {}  # TICKER -> zero-padded 10-digit CIK
_ticker_cache_at: float = 0.0


def _headers() -> dict[str, str]:
    if USER_AGENT == "MISSING":
        raise RuntimeError(
            "SEC_EDGAR_USER_AGENT is not set. SEC requires a descriptive "
            "User-Agent with a contact email, e.g. "
            '`export SEC_EDGAR_USER_AGENT="Jane Doe jane@example.com"`.'
        )
    return {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}


async def _get(url: str, params: dict | None = None) -> Any:
    await _limiter.wait()
    async with httpx.AsyncClient(timeout=30.0, headers=_headers()) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        return r.json()


# ----------------------------------------------------------------------------
# CIK resolution
# ----------------------------------------------------------------------------
def _pad_cik(cik: str | int) -> str:
    digits = "".join(ch for ch in str(cik) if ch.isdigit())
    return digits.zfill(10)


async def _load_ticker_map() -> dict[str, str]:
    """Load and cache the official ticker -> CIK map (refresh daily)."""
    global _ticker_cache, _ticker_cache_at
    if _ticker_cache and (time.time() - _ticker_cache_at) < 86_400:
        return _ticker_cache
    data = await _get(f"{WWW}/files/company_tickers.json")
    mapping: dict[str, str] = {}
    for row in data.values():
        mapping[str(row["ticker"]).upper()] = _pad_cik(row["cik_str"])
    _ticker_cache = mapping
    _ticker_cache_at = time.time()
    return mapping


async def _resolve_cik(ticker_or_cik: str) -> str:
    """Accept a ticker (e.g. 'AAPL') or a CIK (any format) -> 10-digit CIK."""
    s = ticker_or_cik.strip()
    if any(ch.isdigit() for ch in s) and not any(ch.isalpha() for ch in s):
        return _pad_cik(s)
    mapping = await _load_ticker_map()
    cik = mapping.get(s.upper())
    if not cik:
        raise ValueError(
            f"Could not resolve '{ticker_or_cik}' to a CIK. "
            "Try lookup_cik() with a company name, or pass a numeric CIK."
        )
    return cik


# ----------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------
@mcp.tool()
async def lookup_cik(query: str) -> dict:
    """Resolve a ticker symbol or company name to its SEC CIK number.

    Use this when you have a name but no ticker, when a ticker is ambiguous, or
    to confirm the issuer before pulling filings. All other tools also accept a
    ticker directly, so you usually don't need to call this first.

    Args:
        query: A ticker (e.g. "AAPL") or part of a company name (e.g. "Beyond Meat").

    Returns:
        Matching companies with cik, ticker, name, and the EDGAR browse URL.
    """
    mapping = await _load_ticker_map()
    data = await _get(f"{WWW}/files/company_tickers.json")
    q = query.strip().upper()
    results = []
    for row in data.values():
        ticker = str(row["ticker"]).upper()
        name = str(row["title"])
        if q == ticker or q in name.upper():
            cik = _pad_cik(row["cik_str"])
            results.append({
                "cik": cik,
                "ticker": ticker,
                "name": name,
                "edgar_url": f"{WWW}/cgi-bin/browse-edgar?action=getcompany&CIK={cik}",
            })
    # exact ticker matches first
    results.sort(key=lambda r: (r["ticker"] != q, r["name"]))
    return {"query": query, "match_count": len(results), "matches": results[:25]}


def _rows_from_block(block: dict, cik_int: int, wanted: set[str] | None,
                     since: str | None, until: str | None, sink: list,
                     limit: int) -> bool:
    """Append matching filings from one submissions column-block to `sink`.

    A block is either filings.recent or an overflow file: both are dicts of
    parallel arrays (accessionNumber, form, filingDate, ...). Returns True if
    `limit` has been reached and the caller should stop.
    """
    n = len(block.get("accessionNumber", []))
    report = block.get("reportDate", [])
    primary_docs = block.get("primaryDocument", [])
    for i in range(n):
        form = block["form"][i]
        if wanted and form.upper() not in wanted:
            continue
        fdate = block["filingDate"][i]
        if since and fdate < since:
            continue
        if until and fdate > until:
            continue
        accession = block["accessionNumber"][i]
        acc_nodash = accession.replace("-", "")
        primary = primary_docs[i] if i < len(primary_docs) else ""
        base = f"{WWW}/Archives/edgar/data/{cik_int}/{acc_nodash}"
        sink.append({
            "form": form,
            "filing_date": fdate,
            "report_date": report[i] if i < len(report) else "",
            "accession": accession,
            "primary_document": primary,
            "filing_index_url": f"{base}/{accession}-index.htm",
            "primary_doc_url": f"{base}/{primary}" if primary else f"{base}/",
        })
        if len(sink) >= limit:
            return True
    return False


@mcp.tool()
async def company_filings(
    ticker_or_cik: str,
    forms: list[str] | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = 40,
    deep: bool = False,
    max_overflow_files: int = 12,
) -> dict:
    """List an issuer's SEC filings, newest first, with direct document URLs.

    This is the workhorse for filing-type monitoring:
      * forms=["4"]                       -> insider transactions (SURGE UW-5)
      * forms=["S-3","424B5","S-3ASR"]    -> shelf / ATM offerings (SURGE UW-3)
      * forms=["8-K"]                     -> material events, corporate structure (Struct S6)
      * forms=["S-1","424B4"]             -> IPO docs (Pre-IPO, IPO Alpha)
      * forms=["10-K","10-Q"]             -> periodic financials
      * forms=["13F-HR"]                  -> institutional holdings (Income)

    History depth: the submissions API keeps the most recent ~1000 filings in
    one block and spills older ones into dated overflow files. Set deep=True
    (or pass a `since` older than the recent block) to page into those overflow
    files. Each overflow file advertises its date range, so only files that
    overlap your [since, until] window are fetched -- keeping the request small.

    Args:
        ticker_or_cik: Ticker (e.g. "GME") or numeric CIK.
        forms: Optional list of form types to keep (exact match on the SEC code).
        since: Optional ISO "YYYY-MM-DD" lower bound (filings on/after).
        until: Optional ISO "YYYY-MM-DD" upper bound (filings on/before).
        limit: Max filings to return (default 40).
        deep: If True, also search the older overflow files, not just recent.
        max_overflow_files: Safety cap on overflow files fetched (default 12).

    Returns:
        Issuer identity plus a list of filings (form, filing_date, report_date,
        accession, primary_document, filing_index_url, primary_doc_url).
    """
    cik = await _resolve_cik(ticker_or_cik)
    data = await _get(f"{DATA}/submissions/CIK{cik}.json")
    cik_int = int(cik)
    wanted = {f.upper() for f in forms} if forms else None

    filings = data.get("filings", {})
    recent = filings.get("recent", {})
    rows: list[dict] = []
    done = _rows_from_block(recent, cik_int, wanted, since, until, rows, limit)

    overflow = filings.get("files", [])
    # Decide whether to dig into the older overflow files.
    recent_dates = recent.get("filingDate", [])
    oldest_recent = recent_dates[-1] if recent_dates else None
    need_deep = deep or (since is not None and oldest_recent and since < oldest_recent)

    files_fetched = 0
    if need_deep and not done and overflow:
        # Newest overflow files first; skip any whose range can't satisfy the window.
        for f in sorted(overflow, key=lambda x: x.get("filingTo", ""), reverse=True):
            if files_fetched >= max_overflow_files:
                break
            f_to, f_from = f.get("filingTo", ""), f.get("filingFrom", "")
            if since and f_to and f_to < since:
                continue  # entire file predates the window
            if until and f_from and f_from > until:
                continue  # entire file postdates the window
            block = await _get(f"{DATA}/submissions/{f['name']}")
            files_fetched += 1
            if _rows_from_block(block, cik_int, wanted, since, until, rows, limit):
                break

    rows.sort(key=lambda r: r["filing_date"], reverse=True)
    return {
        "cik": cik,
        "name": data.get("name"),
        "tickers": data.get("tickers", []),
        "exchanges": data.get("exchanges", []),
        "filing_count": len(rows),
        "filings": rows,
        "deep_searched": need_deep,
        "overflow_files_fetched": files_fetched,
        "note": ("Recent block only. Set deep=True to include older overflow "
                 "files." if not need_deep else
                 "Includes older overflow files filtered to your date window."),
    }


@mcp.tool()
async def full_text_search(
    query: str,
    forms: list[str] | None = None,
    ticker_or_cik: str | None = None,
    startdt: str | None = None,
    enddt: str | None = None,
    limit: int = 20,
) -> dict:
    """Full-text search across SEC filings (the engine behind sec.gov/edgar/search).

    Indexes filing bodies from 2001 onward (survivorship-free). Use for phrase
    hunts the form-type filter can't catch:
      * query='"at-the-market"', forms=["424B5","S-3"] -> active ATM offering (SURGE UW-3)
      * query='"committed" capacity', forms=["8-K"]    -> customer capex (Struct S5)
      * query="generative AI", forms=["10-K"]          -> AI-deployment language (ThirdWave)
      * query="CFIUS", forms=["S-1"]                   -> foreign-control flag (IPO Alpha)

    Args:
        query: Search phrase. Wrap in double quotes inside the string for an exact phrase.
        forms: Optional list of form types to restrict to.
        ticker_or_cik: Optional issuer filter (ticker or CIK).
        startdt / enddt: Optional ISO date bounds "YYYY-MM-DD".
        limit: Max hits to return (default 20).

    Returns:
        Total hit count and a list of hits (form, filing_date, company, cik,
        accession, document_url).
    """
    params: dict[str, Any] = {"q": query}
    if forms:
        params["forms"] = ",".join(forms)
    if ticker_or_cik:
        params["ciks"] = await _resolve_cik(ticker_or_cik)
    if startdt:
        params["startdt"] = startdt
    if enddt:
        params["enddt"] = enddt

    data = await _get(EFTS, params=params)
    hits_obj = data.get("hits", {})
    total = hits_obj.get("total", {}).get("value", 0)
    hits = []
    for h in hits_obj.get("hits", [])[:limit]:
        src = h.get("_source", {})
        _id = h.get("_id", "")  # e.g. "0000320193-23-000106:aapl-20230930.htm"
        adsh, _, doc = _id.partition(":")
        ciks = src.get("ciks", [])
        cik_int = int(ciks[0]) if ciks else None
        acc_nodash = adsh.replace("-", "")
        url = (
            f"{WWW}/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc}"
            if cik_int and doc else None
        )
        hits.append({
            "form": src.get("root_form") or src.get("file_type"),
            "filing_date": src.get("file_date"),
            "company": (src.get("display_names") or [None])[0],
            "cik": _pad_cik(ciks[0]) if ciks else None,
            "accession": adsh,
            "document_url": url,
        })
    return {
        "query": query,
        "total_hits": total,
        "returned": len(hits),
        "hits": hits,
        "note": "Full-text index covers filings from 2001-present.",
    }


@mcp.tool()
async def xbrl_concept(
    ticker_or_cik: str,
    tag: str,
    taxonomy: str = "us-gaap",
    unit: str | None = None,
) -> dict:
    """Time series of one structured (XBRL) financial concept for an issuer.

    Pulls the as-reported values across every period the issuer has filed, so
    you can chart a trend (margins, coverage, leverage) without scraping HTML.

    Common tags (taxonomy 'us-gaap' unless noted):
      Revenues, RevenueFromContractWithCustomerExcludingAssessedTax,
      NetIncomeLoss, OperatingIncomeLoss, GrossProfit,
      EarningsPerShareDiluted, SellingGeneralAndAdministrativeExpense,
      CashAndCashEquivalentsAtCarryingValue, LongTermDebtNoncurrent,
      NetCashProvidedByUsedInOperatingActivities (-> FCF proxy with capex).

    Args:
        ticker_or_cik: Ticker or numeric CIK.
        tag: The XBRL concept name (case-sensitive, e.g. "OperatingIncomeLoss").
        taxonomy: Usually "us-gaap"; "dei" for entity facts.
        unit: Optional unit filter (e.g. "USD", "USD/shares"). If omitted, the
            first available unit is returned.

    Returns:
        The concept label plus observations (value, unit, fiscal period, frame,
        form, filed date, start/end).
    """
    cik = await _resolve_cik(ticker_or_cik)
    data = await _get(f"{DATA}/api/xbrl/companyconcept/CIK{cik}/{taxonomy}/{tag}.json")
    units = data.get("units", {})
    chosen_unit = unit if unit in units else (next(iter(units), None))
    obs = []
    for o in units.get(chosen_unit, []):
        obs.append({
            "value": o.get("val"),
            "unit": chosen_unit,
            "fy": o.get("fy"),
            "fp": o.get("fp"),
            "frame": o.get("frame"),
            "form": o.get("form"),
            "filed": o.get("filed"),
            "start": o.get("start"),
            "end": o.get("end"),
        })
    obs.sort(key=lambda x: (x.get("end") or x.get("filed") or ""))
    return {
        "cik": cik,
        "entity": data.get("entityName"),
        "taxonomy": taxonomy,
        "tag": tag,
        "label": data.get("label"),
        "unit": chosen_unit,
        "available_units": list(units.keys()),
        "observation_count": len(obs),
        "observations": obs,
    }


@mcp.tool()
async def company_facts(ticker_or_cik: str, tags: list[str] | None = None) -> dict:
    """All (or a filtered subset of) XBRL facts for one issuer in a single call.

    The raw payload can be very large, so pass `tags` to keep only the concepts
    you need (recommended). Without `tags`, only a concept index is returned to
    avoid flooding the context.

    Args:
        ticker_or_cik: Ticker or numeric CIK.
        tags: Optional list of XBRL concept names to return in full.

    Returns:
        Either the latest value per requested tag, or (if no tags given) the
        list of available concepts so you can pick.
    """
    cik = await _resolve_cik(ticker_or_cik)
    data = await _get(f"{DATA}/api/xbrl/companyfacts/CIK{cik}.json")
    facts = data.get("facts", {})
    if not tags:
        index = {tax: sorted(concepts.keys()) for tax, concepts in facts.items()}
        return {
            "cik": cik,
            "entity": data.get("entityName"),
            "available_concepts": index,
            "note": "No tags requested. Re-call with tags=[...] to pull values "
                    "for specific concepts.",
        }

    wanted = set(tags)
    out: dict[str, Any] = {}
    for tax, concepts in facts.items():
        for tag, body in concepts.items():
            if tag not in wanted:
                continue
            units = body.get("units", {})
            unit = next(iter(units), None)
            series = units.get(unit, [])
            latest = max(series, key=lambda o: o.get("end") or "", default=None)
            out[tag] = {
                "taxonomy": tax,
                "label": body.get("label"),
                "unit": unit,
                "latest_value": latest.get("val") if latest else None,
                "latest_period_end": latest.get("end") if latest else None,
                "latest_form": latest.get("form") if latest else None,
                "observation_count": len(series),
            }
    return {"cik": cik, "entity": data.get("entityName"), "facts": out}


@mcp.tool()
async def xbrl_frames(
    tag: str,
    period: str,
    unit: str = "USD",
    taxonomy: str = "us-gaap",
) -> dict:
    """One financial concept across ALL reporting companies for a single period.

    Useful for screening / ranking the universe on a metric (e.g. find every
    issuer's revenue for CY2024). Period formats:
        annual:     "CY2024"
        quarterly:  "CY2024Q1"
        instant:    "CY2024Q1I"   (balance-sheet point-in-time concepts)

    Args:
        tag: XBRL concept name (e.g. "Revenues").
        period: Frame period string as above.
        unit: Unit (default "USD"; use "USD-per-shares" for per-share concepts).
        taxonomy: Usually "us-gaap".

    Returns:
        Per-company observations (cik, entity, value, accession-end) for the period.
    """
    data = await _get(f"{DATA}/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json")
    rows = [
        {
            "cik": _pad_cik(d.get("cik")),
            "entity": d.get("entityName"),
            "value": d.get("val"),
            "end": d.get("end"),
        }
        for d in data.get("data", [])
    ]
    return {
        "tag": tag,
        "taxonomy": taxonomy,
        "unit": unit,
        "period": period,
        "label": data.get("label"),
        "company_count": len(rows),
        "data": rows,
    }


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "stdio").lower()
    if transport in ("http", "streamable-http", "streamable_http"):
        mcp.settings.host = os.environ.get("HOST", "0.0.0.0")
        mcp.settings.port = int(os.environ.get("PORT", "8000"))
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
