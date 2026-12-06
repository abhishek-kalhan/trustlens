"""
Prospective collector script.

Polls the newest messages per ticker on a recurring cycle. Shares the
live_messages table and trustlens.db file with backfill_set.py so
historical and live data land in one place. Uses max_id backward
pagination to close any gap since the last poll, since the endpoint
has no confirmed "give me everything newer than X" parameter.
"""

import argparse
import json
import sqlite3
import time
from datetime import datetime, timezone

from stocktwits_client import StockTwitsClient

TICKERS = [
    "META", "TSLA", "WMT", "XOM", "BAC", "MRNA", "BA", "AAPL",
]


def init_db(db):
    conn = sqlite3.connect(db)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS live_messages (
            id INTEGER,
            ticker TEXT,
            user_id INTEGER,
            username TEXT,
            body TEXT,
            sentiment TEXT,
            symbols TEXT,
            created_at TEXT,
            collected_at TEXT,
            raw_json TEXT,
            PRIMARY KEY (id, ticker)
        )
    """)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(live_messages)")}
    if "collected_at" not in cols:
        conn.execute("ALTER TABLE live_messages ADD COLUMN collected_at TEXT")
    if "raw_json" not in cols:
        conn.execute("ALTER TABLE live_messages ADD COLUMN raw_json TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_live_ticker_date ON live_messages(ticker, created_at)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS poll_state (
            ticker TEXT PRIMARY KEY,
            last_seen_id INTEGER,
            last_polled_at TEXT
        )
    """)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.commit()
    return conn


def extract_sentiment(message):
    entities = message.get("entities") or {}
    sentiment = entities.get("sentiment") or {}
    return sentiment.get("basic")


def extract_symbols(message):
    return ",".join(s.get("symbol", "") for s in (message.get("symbols") or []))


def store_messages(conn, ticker, messages, collected_at):
    rows = []
    for m in messages:
        user = m.get("user") or {}
        rows.append((
            m["id"], ticker, user.get("id"), user.get("username"),
            m.get("body"), extract_sentiment(m), extract_symbols(m), m.get("created_at"),
            collected_at, json.dumps(m),
        ))
    cur = conn.executemany(
        "INSERT OR IGNORE INTO live_messages "
        "(id, ticker, user_id, username, body, sentiment, symbols, created_at, collected_at, raw_json) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    return cur.rowcount


def poll_ticker(client, conn, ticker, max_backfill_pages):
    row = conn.execute(
        "SELECT last_seen_id FROM poll_state WHERE ticker = ?", (ticker,)
    ).fetchone()
    last_seen_id = row[0] if row else None

    data = client.fetch_page(ticker)
    if data is None:
        print(f"{ticker}: fetch failed, skipping")
        return 0

    messages = data.get("messages") or []
    if not messages:
        print(f"{ticker}: no messages returned")
        return 0

    collected_at = datetime.now(timezone.utc).isoformat()
    new_total = store_messages(conn, ticker, messages, collected_at)
    newest_id = max(m["id"] for m in messages)
    oldest_id = min(m["id"] for m in messages)

    pages = 1
    while last_seen_id is not None and oldest_id > last_seen_id + 1 and pages < max_backfill_pages:
        data = client.fetch_page(ticker, max_id=oldest_id)
        if data is None:
            print(f"{ticker}: gap fill failed, stopping early this cycle")
            break
        messages = data.get("messages") or []
        if not messages:
            break
        new_total += store_messages(conn, ticker, messages, collected_at)
        oldest_id = min(m["id"] for m in messages)
        pages += 1

    if pages >= max_backfill_pages:
        print(f"{ticker}: gap larger than {max_backfill_pages} pages, "
              f"rerun backfill_set.py for this ticker to close it fully")
    elif pages > 1:
        print(f"{ticker}: gap detected, closed with {pages} pages")

    conn.execute("""
        INSERT INTO poll_state (ticker, last_seen_id, last_polled_at)
        VALUES (?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            last_seen_id = excluded.last_seen_id,
            last_polled_at = excluded.last_polled_at
    """, (ticker, newest_id, collected_at))
    conn.commit()

    print(f"{ticker}: +{new_total} new (last id {newest_id})")
    return new_total


def run(db, interval, max_cycles, max_backfill_pages):
    conn = init_db(db)
    client = StockTwitsClient()

    cycle = 0
    while True:
        cycle += 1
        if max_cycles and cycle > max_cycles:
            print("cycle limit reached")
            break

        print(f"poll cycle {cycle} started: {datetime.now(timezone.utc).isoformat()}")
        total_new = 0
        for ticker in TICKERS:
            try:
                total_new += poll_ticker(client, conn, ticker, max_backfill_pages)
            except Exception as e:
                print(f"{ticker}: unexpected error, skipping this cycle - {type(e).__name__}: {e}")

        try:
            total_stored = conn.execute("SELECT COUNT(*) FROM live_messages").fetchone()[0]
            print(f"cycle {cycle} done: {total_new} new, {total_stored} total stored\n")
        except Exception as e:
            print(f"cycle {cycle} done: {total_new} new (count query failed - {type(e).__name__}: {e})\n")

        if max_cycles and cycle >= max_cycles:
            break
        time.sleep(interval)

    conn.close()


def status(db):
    conn = init_db(db)
    rows = conn.execute("""
        SELECT ticker, last_seen_id, last_polled_at
        FROM poll_state ORDER BY ticker
    """).fetchall()
    for ticker, last_id, polled_at in rows:
        print(f"{ticker:6s} last_id {last_id or 0:12d} last_polled {(polled_at or '')[:19]}")
    total = conn.execute("SELECT count(*) FROM live_messages").fetchone()[0]
    print(f"total rows in live_messages {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="trustlens.db")
    parser.add_argument("--interval", type=float, default=300.0)
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument("--max-backfill-pages", type=int, default=50)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    if args.status:
        status(args.db)
    else:
        run(args.db, args.interval, args.max_cycles, args.max_backfill_pages)