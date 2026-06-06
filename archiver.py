"""
PIT Archiver — point-in-time snapshot store for the framework's PIT_NONE sources
================================================================================

The framework data blueprint's risk ledger is blunt: the sources that feed
SCORING/TRIGGER but only ever publish *today's* value — social mention velocity,
borrow rate / utilization, bot-adjusted hype, secondary private-market prices —
are PIT_NONE. If you don't snapshot them starting now, SURGE's pending R1 OOS
test and Pre-IPO's vintage weighting are silently invalid, because the history
needed to backtest them never existed.

This module is that snapshot store. It is deliberately:
  * Append-only      — every observation is an immutable row; nothing is ever
                       updated or deleted, so an as-of query is honest.
  * Source-agnostic  — one generic record() call ingests any (source, entity,
                       metric, value, observed_at) tuple you legitimately have.
  * Derived-only     — for LIC_NO_REDIST sources (news), store the derived
                       SIGNAL (a score/label), never the copyrighted text.

Licensing guardrails (from the blueprint):
  * ApeWisdom is the ONLY source this module fetches automatically — it is free
    with an open API, tagged LIC_TOS_CHECK (review terms before automating).
  * Fintel, S3 Partners/IBKR, SentimentInvestor, X/StockTwits, PitchBook/Forge
    are gated / paid / ToS-restricted. This module does NOT scrape them. You
    push values you obtained through your own authorized access via record().

CLI (point cron at these):
    python archiver.py init
    python archiver.py apewisdom GME AMC BBBY            # snapshot now
    python archiver.py record SRC-FINTEL GME borrow_fee 42.5 --unit pct
    python archiver.py velocity GME mentions --window-hours 120
    python archiver.py coverage

Config:
    ARCHIVE_DB_PATH   path to the SQLite file (default ./pit_archive.db)
    SEC_EDGAR_USER_AGENT  reused as the ApeWisdom contact UA (good web citizenship)
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from datetime import datetime, timezone, timedelta
from typing import Any

DB_PATH = os.environ.get("ARCHIVE_DB_PATH", "pit_archive.db")
APEWISDOM = "https://apewisdom.io/api/v1.0/filter"
UA = os.environ.get("SEC_EDGAR_USER_AGENT", "pit-archiver (contact: set SEC_EDGAR_USER_AGENT)")


# ----------------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(db_path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")      # safe concurrent cron + server
    conn.execute("PRAGMA synchronous=NORMAL")
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS snapshots(
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            source      TEXT NOT NULL,   -- SRC-APEWISDOM, SRC-FINTEL, ...
            entity      TEXT NOT NULL,   -- ticker or other key
            metric      TEXT NOT NULL,   -- mentions, rank, borrow_fee, ahi, implied_val
            value       REAL,            -- numeric derived value
            value_text  TEXT,            -- short derived label ONLY (never article text)
            unit        TEXT,
            observed_at TEXT NOT NULL,   -- when the value was TRUE (point-in-time)
            captured_at TEXT NOT NULL,   -- when we recorded it
            meta        TEXT             -- small JSON of provenance
        )
    """)
    conn.execute("""CREATE INDEX IF NOT EXISTS ix_lookup
                    ON snapshots(source, entity, metric, observed_at)""")
    conn.commit()


# Keep derived labels short so nobody accidentally stores copyrighted text.
_VALUE_TEXT_MAX = 280


def record(conn: sqlite3.Connection, source: str, entity: str, metric: str,
           value: float | None = None, value_text: str | None = None,
           unit: str | None = None, observed_at: str | None = None,
           meta: dict | None = None) -> int:
    """Append one immutable observation. Returns the new row id."""
    if value is None and value_text is None:
        raise ValueError("Provide at least one of value or value_text.")
    if value_text and len(value_text) > _VALUE_TEXT_MAX:
        raise ValueError(
            f"value_text exceeds {_VALUE_TEXT_MAX} chars. Store a DERIVED signal "
            "(score/label), not source text — LIC_NO_REDIST sources forbid "
            "storing the original article/post text."
        )
    cur = conn.execute(
        """INSERT INTO snapshots
           (source, entity, metric, value, value_text, unit, observed_at, captured_at, meta)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (source.upper(), entity.upper(), metric, value, value_text, unit,
         observed_at or _now(), _now(), json.dumps(meta) if meta else None),
    )
    conn.commit()
    return cur.lastrowid


def get_history(conn: sqlite3.Connection, source: str, entity: str, metric: str,
                start: str | None = None, end: str | None = None,
                limit: int = 500) -> list[dict]:
    sql = ["SELECT * FROM snapshots WHERE source=? AND entity=? AND metric=?"]
    args: list[Any] = [source.upper(), entity.upper(), metric]
    if start:
        sql.append("AND observed_at >= ?"); args.append(start)
    if end:
        sql.append("AND observed_at <= ?"); args.append(end)
    sql.append("ORDER BY observed_at ASC LIMIT ?"); args.append(limit)
    return [dict(r) for r in conn.execute(" ".join(sql), args).fetchall()]


def get_asof(conn: sqlite3.Connection, source: str, entity: str, metric: str,
             asof: str) -> dict | None:
    """The value as it was KNOWN at `asof` — latest observation on/before it."""
    row = conn.execute(
        """SELECT * FROM snapshots
           WHERE source=? AND entity=? AND metric=? AND observed_at <= ?
           ORDER BY observed_at DESC LIMIT 1""",
        (source.upper(), entity.upper(), metric, asof),
    ).fetchone()
    return dict(row) if row else None


def compute_velocity(conn: sqlite3.Connection, entity: str, metric: str = "mentions",
                     source: str = "SRC-APEWISDOM", window_hours: float = 120,
                     baseline_hours: float = 24) -> dict:
    """Derive a rate-of-change reading (SURGE S2) from the OWN archive.

    Velocity is a rate, so it cannot be read from a single live value — that is
    exactly why it must be archived. This compares the latest snapshot against a
    baseline taken `baseline_hours` into the window and reports the multiple,
    the per-hour slope, and the latest reading's age so the caller can apply the
    framework's decay (0.80x at 3-5d, 0.25x after 7d).
    """
    now = datetime.now(timezone.utc)
    start = (now - timedelta(hours=window_hours)).isoformat()
    series = get_history(conn, source, entity, metric, start=start, limit=10000)
    if len(series) < 2:
        return {"entity": entity.upper(), "metric": metric, "status": "INSUFFICIENT",
                "points": len(series),
                "note": "Need >=2 snapshots in the window. Keep cron running."}

    latest = series[-1]
    # baseline = the observation closest to `baseline_hours` after the window start
    target = now - timedelta(hours=window_hours - baseline_hours)
    baseline = min(series, key=lambda r: abs(
        datetime.fromisoformat(r["observed_at"]) - target))

    lv, bv = latest["value"], baseline["value"]
    dt_h = (datetime.fromisoformat(latest["observed_at"])
            - datetime.fromisoformat(baseline["observed_at"])).total_seconds() / 3600.0
    age_h = (now - datetime.fromisoformat(latest["observed_at"])).total_seconds() / 3600.0
    ratio = (lv / bv) if (bv not in (0, None) and lv is not None) else None
    slope = ((lv - bv) / dt_h) if (dt_h and lv is not None and bv is not None) else None
    return {
        "entity": entity.upper(), "metric": metric, "source": source.upper(),
        "status": "OK", "points": len(series),
        "baseline_value": bv, "baseline_at": baseline["observed_at"],
        "latest_value": lv, "latest_at": latest["observed_at"],
        "velocity_multiple": round(ratio, 3) if ratio is not None else None,
        "per_hour_slope": round(slope, 4) if slope is not None else None,
        "latest_age_hours": round(age_h, 2),
        "note": "Apply SURGE S2 decay using latest_age_hours.",
    }


def coverage(conn: sqlite3.Connection) -> list[dict]:
    """What is archived, with date span and count per (source, entity, metric)."""
    rows = conn.execute("""
        SELECT source, entity, metric, COUNT(*) n,
               MIN(observed_at) first, MAX(observed_at) last
        FROM snapshots GROUP BY source, entity, metric ORDER BY source, entity, metric
    """).fetchall()
    return [dict(r) for r in rows]


# ----------------------------------------------------------------------------
# ApeWisdom (the one free auto-fetch source) — uses stdlib to keep deps light
# ----------------------------------------------------------------------------

def fetch_apewisdom(filter_name: str = "all", max_pages: int = 3) -> list[dict]:
    """Pull current Reddit/WSB mention data. Free API, tagged LIC_TOS_CHECK."""
    import urllib.request
    out: list[dict] = []
    for page in range(1, max_pages + 1):
        url = f"{APEWISDOM}/{filter_name}/page/{page}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        out.extend(data.get("results", []))
        if page >= int(data.get("pages", page)):
            break
    return out


def snapshot_apewisdom(conn: sqlite3.Connection, tickers: list[str],
                       filter_name: str = "all") -> dict:
    """Fetch ApeWisdom now and append mentions / upvotes / rank for each ticker."""
    rows = fetch_apewisdom(filter_name)
    by_ticker = {str(r.get("ticker", "")).upper(): r for r in rows}
    observed = _now()
    recorded, missing = [], []
    for t in (x.upper() for x in tickers):
        r = by_ticker.get(t)
        if not r:
            missing.append(t)
            continue
        meta = {"filter": filter_name, "name": r.get("name")}
        for metric, key, unit in [("mentions", "mentions", "count"),
                                   ("upvotes", "upvotes", "count"),
                                   ("rank", "rank", "rank")]:
            if r.get(key) is not None:
                record(conn, "SRC-APEWISDOM", t, metric,
                       value=float(r[key]), unit=unit, observed_at=observed, meta=meta)
        recorded.append(t)
    return {"observed_at": observed, "filter": filter_name,
            "recorded": recorded, "not_found": missing,
            "tos_note": "ApeWisdom is LIC_TOS_CHECK — review its terms before "
                        "automating sustained polling."}


# ----------------------------------------------------------------------------
# CLI for cron
# ----------------------------------------------------------------------------

def _main() -> None:
    p = argparse.ArgumentParser(description="PIT snapshot archiver")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    a = sub.add_parser("apewisdom"); a.add_argument("tickers", nargs="+")
    a.add_argument("--filter", default="all")
    r = sub.add_parser("record")
    r.add_argument("source"); r.add_argument("entity"); r.add_argument("metric")
    r.add_argument("value", type=float); r.add_argument("--unit")
    r.add_argument("--observed-at"); r.add_argument("--text")
    v = sub.add_parser("velocity")
    v.add_argument("entity"); v.add_argument("metric", nargs="?", default="mentions")
    v.add_argument("--window-hours", type=float, default=120)
    sub.add_parser("coverage")
    args = p.parse_args()

    conn = connect()
    if args.cmd == "init":
        print(f"Archive ready at {os.path.abspath(DB_PATH)}")
    elif args.cmd == "apewisdom":
        print(json.dumps(snapshot_apewisdom(conn, args.tickers, args.filter), indent=2))
    elif args.cmd == "record":
        rid = record(conn, args.source, args.entity, args.metric, value=args.value,
                     value_text=args.text, unit=args.unit, observed_at=args.observed_at)
        print(f"recorded row {rid}")
    elif args.cmd == "velocity":
        print(json.dumps(compute_velocity(conn, args.entity, args.metric,
                                          window_hours=args.window_hours), indent=2))
    elif args.cmd == "coverage":
        print(json.dumps(coverage(conn), indent=2))
    conn.close()


if __name__ == "__main__":
    _main()
