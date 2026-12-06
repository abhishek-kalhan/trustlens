"""
Resumable historical backfill.

Usage:
    python historical_backfill.py AAPL
    python historical_backfill.py AAPL --until 2023-01-01
    python historical_backfill.py AAPL --max-minutes 60

"""
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "stocktwits.db"
DB_PATH.parent.mkdir(exist_ok=True)
import argparse
import json
import sqlite3
import time
from datetime import datetime, timezone

from stocktwits_client import StockTwitsClient


def init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY,
            ticker TEXT NOT NULL,
            user_id INTEGER,
            username TEXT,
            body TEXT,
            created_at TEXT,
            sentiment TEXT,
            collected_at TEXT,
            raw_json TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS backfill_checkpoints (
            ticker TEXT PRIMARY KEY,
            oldest_id INTEGER,
            oldest_ts TEXT,
            pages_fetched INTEGER,
            updated_at TEXT
        )
    """)
    conn.commit()


def extract_sentiment(message):
    entities = message.get("entities") or {}
    sentiment = entities.get("sentiment")
    if sentiment:
        return sentiment.get("basic")
    return None


def load_checkpoint(conn, ticker):
    row = conn.execute(
        "SELECT oldest_id, oldest_ts, pages_fetched FROM backfill_checkpoints WHERE ticker = ?",
        (ticker,),
    ).fetchone()
    if row:
        return {"oldest_id": row[0], "oldest_ts": row[1], "pages_fetched": row[2]}
    return None


def save_checkpoint(conn, ticker, oldest_id, oldest_ts, pages_fetched):
    conn.execute("""
        INSERT INTO backfill_checkpoints (ticker, oldest_id, oldest_ts, pages_fetched, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            oldest_id = excluded.oldest_id,
            oldest_ts = excluded.oldest_ts,
            pages_fetched = excluded.pages_fetched,
            updated_at = excluded.updated_at
    """, (ticker, oldest_id, oldest_ts, pages_fetched, datetime.now(timezone.utc).isoformat()))
    conn.commit()


def store_messages(conn, ticker, messages):
    collected_at = datetime.now(timezone.utc).isoformat()
    new_count = 0
    for m in messages:
        user = m.get("user", {}) or {}
        row = (
            m["id"],
            ticker,
            user.get("id"),
            user.get("username"),
            m.get("body"),
            m.get("created_at"),
            extract_sentiment(m),
            collected_at,
            json.dumps(m),
        )
        cur = conn.execute(
            "INSERT OR IGNORE INTO messages "
            "(id, ticker, user_id, username, body, created_at, sentiment, collected_at, raw_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            row,
        )
        if cur.rowcount:
            new_count += 1
    conn.commit()
    return new_count


def run_backfill(ticker, until=None, max_minutes=None):
    ticker = ticker.upper()
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    client = StockTwitsClient()

    checkpoint = load_checkpoint(conn, ticker)
    if checkpoint:
        oldest_id = checkpoint["oldest_id"]
        oldest_ts = checkpoint["oldest_ts"]
        pages_fetched = checkpoint["pages_fetched"]
        start_pages = pages_fetched
        print(f"Resuming {ticker} from checkpoint: page {pages_fetched}, "
              f"oldest so far {oldest_ts} (id {oldest_id})\n")
    else:
        oldest_id = None
        oldest_ts = None
        pages_fetched = 0
        start_pages = 0
        print(f"Starting fresh backfill for {ticker}\n")

    until_dt = None
    if until:
        until_dt = datetime.fromisoformat(until).replace(tzinfo=timezone.utc)

    start_time = time.monotonic()
    total_new = 0
    stop_reason = None

    while True:
        elapsed_min = (time.monotonic() - start_time) / 60
        if max_minutes and elapsed_min >= max_minutes:
            stop_reason = f"reached max_minutes limit ({max_minutes})"
            break

        pages_fetched += 1
        data = client.fetch_page(ticker, max_id=oldest_id)

        if data is None:
            stop_reason = "request failed after retries (checkpoint preserved, safe to resume)"
            pages_fetched -= 1
            break

        messages = data.get("messages", [])
        if not messages:
            stop_reason = "empty page, no more messages, backfill complete for this ticker"
            pages_fetched -= 1
            break

        new_count = store_messages(conn, ticker, messages)
        total_new += new_count

        page_oldest = min(messages, key=lambda m: m["id"])
        page_oldest_ts = page_oldest["created_at"]

        if oldest_ts is not None and page_oldest_ts >= oldest_ts:
            stop_reason = "timestamps stopped decreasing (loop or end of history)"
            pages_fetched -= 1
            break

        oldest_id = page_oldest["id"]
        oldest_ts = page_oldest_ts

        # Checkpoint after every page. A kill after this point only
        # loses the next, not-yet-started request.
        save_checkpoint(conn, ticker, oldest_id, oldest_ts, pages_fetched)

        print(f"Page {pages_fetched}: {new_count} new, oldest so far {oldest_ts} "
              f"(elapsed {elapsed_min:.1f} min)")

        if until_dt:
            try:
                got_dt = datetime.fromisoformat(page_oldest_ts.replace("Z", "+00:00"))
                if got_dt <= until_dt:
                    stop_reason = f"reached target date {until}"
                    break
            except ValueError:
                pass

    print("\n--- Summary ---")
    print(f"Ticker:            {ticker}")
    print(f"Pages this run:    {pages_fetched - start_pages}")
    print(f"Total pages saved: {pages_fetched}")
    print(f"New messages:      {total_new}")
    print(f"Oldest reached:    {oldest_ts}")
    print(f"Stopped because:   {stop_reason}")
    print("Checkpoint saved. Re-running this command will resume from here.")
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resumable backward backfill of StockTwits history")
    parser.add_argument("ticker", help="Ticker symbol, e.g. AAPL")
    parser.add_argument("--until", help="Stop once messages from this date or earlier are reached (YYYY-MM-DD)")
    parser.add_argument("--max-minutes", type=float, default=None,
                         help="Stop after this many minutes (omit to run until complete or --until reached)")
    args = parser.parse_args()

    run_backfill(args.ticker, until=args.until, max_minutes=args.max_minutes)
    