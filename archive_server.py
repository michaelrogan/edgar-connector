"""
PIT Archive MCP Connector
=========================

Exposes the point-in-time snapshot store (archiver.py) to Claude so framework
runs can both RECORD today's PIT_NONE values and READ them back as-of any past
date. Pair it with the cron CLI in archiver.py, which does the scheduled capture
of the one free auto-fetch source (ApeWisdom); this server lets Claude push the
gated/paid values you obtain yourself and query the whole history.

Transports (same pattern as the EDGAR server):
    MCP_TRANSPORT=stdio   (default)  -> Claude Desktop testing
    MCP_TRANSPORT=http               -> hosted URL for a claude.ai project (/mcp)

Storage: ARCHIVE_DB_PATH (default ./pit_archive.db). For a hosted deployment,
put this on a PERSISTENT volume shared with the cron job — an ephemeral
container filesystem would discard your point-in-time history on restart.

SECURITY: this server WRITES to your archive. Unlike the read-only EDGAR
connector, do not expose it publicly without auth — anyone with the URL could
inject snapshots and poison your backtests.
"""

from __future__ import annotations

import os
from mcp.server.fastmcp import FastMCP
import archiver

mcp = FastMCP("pit-archive")


def _conn():
    # One short-lived connection per call keeps SQLite happy across async calls.
    return archiver.connect()


@mcp.tool()
def record_snapshot(
    source: str,
    entity: str,
    metric: str,
    value: float | None = None,
    value_text: str | None = None,
    unit: str | None = None,
    observed_at: str | None = None,
    note: str | None = None,
) -> dict:
    """Append one immutable point-in-time observation to the archive.

    Use this to capture a PIT_NONE value you legitimately have right now —
    typically from a gated/paid source this server must NOT scrape itself:
      * SRC-FINTEL  / borrow_fee, utilization   (SURGE S1 proxy, IPO Alpha)
      * SRC-S3      / borrow_fee                 (SURGE institutional proxy)
      * SRC-SENTINV / ahi, sgp                   (SURGE S2 bot-adjusted)
      * SRC-PRIVMKT / implied_val                (Pre-IPO routing/VCS)
      * SRC-FORGE   / secondary_price            (Pre-IPO dim-03)
      * SRC-NEWS    / sentiment (DERIVED score)  (store the signal, NOT text)

    Args:
        source: Blueprint source id, e.g. "SRC-FINTEL".
        entity: Ticker or other key, e.g. "GME".
        metric: What is measured, e.g. "borrow_fee".
        value: Numeric value (preferred).
        value_text: Short DERIVED label only (<=280 chars). Never store
            copyrighted article/post text — LIC_NO_REDIST forbids it.
        unit: e.g. "pct", "count", "USD", "score".
        observed_at: ISO timestamp the value was true. Defaults to now (UTC).
        note: Optional short provenance note.
    Returns:
        The new row id and the stored observation.
    """
    conn = _conn()
    try:
        meta = {"note": note} if note else None
        rid = archiver.record(conn, source, entity, metric, value=value,
                              value_text=value_text, unit=unit,
                              observed_at=observed_at, meta=meta)
        return {"row_id": rid, "source": source.upper(), "entity": entity.upper(),
                "metric": metric, "value": value, "value_text": value_text,
                "unit": unit, "observed_at": observed_at or "now"}
    finally:
        conn.close()


@mcp.tool()
def snapshot_apewisdom(tickers: list[str], filter_name: str = "all") -> dict:
    """Fetch ApeWisdom (free Reddit/WSB mentions) NOW and archive it.

    Records mentions, upvotes, and rank for each ticker with the current
    timestamp. This is the SURGE S2 baseline denominator; velocity must be
    derived from the accumulated series (see compute_velocity), not a single
    reading. ApeWisdom is LIC_TOS_CHECK — review terms before heavy automation;
    for sustained capture, prefer the archiver.py cron entry over polling here.

    Args:
        tickers: Symbols to snapshot, e.g. ["GME","AMC"].
        filter_name: ApeWisdom filter ("all", "wallstreetbets", "all-stocks").
    Returns:
        What was recorded and which tickers were not found in the feed.
    """
    conn = _conn()
    try:
        return archiver.snapshot_apewisdom(conn, tickers, filter_name)
    finally:
        conn.close()


@mcp.tool()
def get_history(source: str, entity: str, metric: str,
                start: str | None = None, end: str | None = None,
                limit: int = 300) -> dict:
    """Read the archived time series for one (source, entity, metric).

    Args:
        source / entity / metric: e.g. "SRC-APEWISDOM", "GME", "mentions".
        start / end: Optional ISO bounds on observed_at.
        limit: Max rows (oldest-first), default 300.
    Returns:
        Ordered observations (value, unit, observed_at, captured_at).
    """
    conn = _conn()
    try:
        rows = archiver.get_history(conn, source, entity, metric, start, end, limit)
        return {"source": source.upper(), "entity": entity.upper(), "metric": metric,
                "count": len(rows),
                "series": [{"value": r["value"], "value_text": r["value_text"],
                            "unit": r["unit"], "observed_at": r["observed_at"]}
                           for r in rows]}
    finally:
        conn.close()


@mcp.tool()
def get_asof(source: str, entity: str, metric: str, asof: str) -> dict:
    """Point-in-time read: the value as it was KNOWN at `asof`.

    This is the anti-hindsight primitive — backtest scoring should pull inputs
    with get_asof(score_date) so it never sees data that didn't exist yet.

    Args:
        source / entity / metric: the series.
        asof: ISO timestamp/date to evaluate as-of.
    Returns:
        The latest observation on/before `asof`, or a not-found marker.
    """
    conn = _conn()
    try:
        row = archiver.get_asof(conn, source, entity, metric, asof)
        if not row:
            return {"found": False, "asof": asof,
                    "note": "No snapshot on/before that date. The archive only "
                            "knows what was captured from its start date onward."}
        return {"found": True, "asof": asof, "value": row["value"],
                "value_text": row["value_text"], "unit": row["unit"],
                "observed_at": row["observed_at"]}
    finally:
        conn.close()


@mcp.tool()
def compute_velocity(entity: str, metric: str = "mentions",
                     source: str = "SRC-APEWISDOM",
                     window_hours: float = 120, baseline_hours: float = 24) -> dict:
    """Derive a rate-of-change reading (SURGE S2) from the archive itself.

    Returns the velocity multiple vs baseline, the per-hour slope, and the
    latest reading's age so SURGE can apply its S2 decay (0.80x at 3-5d,
    0.25x after 7d). Needs >=2 snapshots in the window.
    """
    conn = _conn()
    try:
        return archiver.compute_velocity(conn, entity, metric, source,
                                         window_hours, baseline_hours)
    finally:
        conn.close()


@mcp.tool()
def coverage_report() -> dict:
    """Backtest-readiness view: every archived series with its span and count.

    Use this to see which PIT_NONE inputs actually have enough history to
    backtest, and which only started accumulating recently (and so still can't
    support SURGE's R1 OOS test or Pre-IPO vintage weighting yet).
    """
    conn = _conn()
    try:
        cov = archiver.coverage(conn)
        return {"series_count": len(cov),
                "coverage": [{"source": c["source"], "entity": c["entity"],
                              "metric": c["metric"], "observations": c["n"],
                              "first": c["first"], "last": c["last"]} for c in cov]}
    finally:
        conn.close()


if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "stdio").lower()
    if transport in ("http", "streamable-http", "streamable_http"):
        mcp.settings.host = os.environ.get("HOST", "0.0.0.0")
        mcp.settings.port = int(os.environ.get("PORT", "8001"))
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
