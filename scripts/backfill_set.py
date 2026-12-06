import argparse
import http.client
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

TICKERS = [
    "WMT", "BAC", "XOM", "MRNA", "BA", "META", "TSLA", "AAPL",
]

URL = "https://api.stocktwits.com/api/2/streams/symbol/{}.json"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


def setup(conn):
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
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS backfill_state (
            ticker TEXT PRIMARY KEY,
            cursor INTEGER,
            oldest_seen TEXT,
            pages INTEGER DEFAULT 0,
            rows INTEGER DEFAULT 0,
            status TEXT DEFAULT 'active',
            updated_at TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_live_ticker_date ON live_messages(ticker, created_at)")
    for t in TICKERS:
        conn.execute("INSERT OR IGNORE INTO backfill_state (ticker, updated_at) VALUES (?, ?)",
                     (t, datetime.now(timezone.utc).isoformat()))
    conn.commit()


def fetch(ticker, cursor, timeout):
    url = URL.format(ticker)
    if cursor:
        url += f"?max={cursor}"
    req = Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def store(conn, ticker, messages):
    rows = []
    for m in messages:
        sent = None
        ent = m.get("entities") or {}
        basic = (ent.get("sentiment") or {})
        if basic:
            sent = basic.get("basic")
        syms = ",".join(s.get("symbol", "") for s in (m.get("symbols") or []))
        user = m.get("user") or {}
        rows.append((
            m["id"], ticker, user.get("id"), user.get("username"),
            m.get("body"), sent, syms, m.get("created_at"),
        ))
    cur = conn.executemany(
        "INSERT OR IGNORE INTO live_messages "
        "(id, ticker, user_id, username, body, sentiment, symbols, created_at) "
        "VALUES (?,?,?,?,?,?,?,?)", rows
    )
    return cur.rowcount


def oldest(messages):
    stamps = [m.get("created_at") for m in messages if m.get("created_at")]
    return min(stamps) if stamps else None


def run(db, target, delay, timeout, max_cycles):
    conn = sqlite3.connect(db)
    setup(conn)
    target_iso = f"{target}T00:00:00Z"

    cycle = 0
    rate_limit_hits = 0
    while True:
        cycle += 1
        if max_cycles and cycle > max_cycles:
            print("cycle limit reached")
            break

        placeholders = ",".join("?" for _ in TICKERS)
        active = conn.execute(
            f"SELECT ticker, cursor FROM backfill_state "
            f"WHERE status = 'active' AND ticker IN ({placeholders}) ORDER BY ticker",
            TICKERS
        ).fetchall()
        if not active:
            print("all tickers complete")
            break

        for ticker, cursor in active:
            time.sleep(delay)
            try:
                data = fetch(ticker, cursor, timeout)
            except HTTPError as e:
                if e.code == 429:
                    rate_limit_hits += 1
                    backoff = min(300 * rate_limit_hits, 1800)
                    print(f"{ticker} rate limited, backing off {backoff}s")
                    time.sleep(backoff)
                    continue
                if e.code == 404:
                    conn.execute(
                        "UPDATE backfill_state SET status = ?, updated_at = ? WHERE ticker = ?",
                        (f"http{e.code}", datetime.now(timezone.utc).isoformat(), ticker))
                    conn.commit()
                    print(f"{ticker} stopped, http {e.code}")
                    continue
                print(f"{ticker} http {e.code}, skipping this cycle")
                continue
            except (URLError, TimeoutError, json.JSONDecodeError,
                    http.client.HTTPException, ConnectionError) as e:
                print(f"{ticker} error {type(e).__name__}, skipping this cycle")
                continue

            messages = data.get("messages") or []
            rate_limit_hits = 0
            if not messages:
                conn.execute(
                    "UPDATE backfill_state SET status = 'exhausted', updated_at = ? WHERE ticker = ?",
                    (datetime.now(timezone.utc).isoformat(), ticker))
                conn.commit()
                print(f"{ticker} exhausted, no more pages")
                continue

            new = store(conn, ticker, messages)
            old = oldest(messages)
            next_cursor = min(m["id"] for m in messages)

            status = "active"
            if old and old < target_iso:
                status = "done"

            conn.execute("""
                UPDATE backfill_state
                SET cursor = ?, oldest_seen = ?, pages = pages + 1,
                    rows = rows + ?, status = ?, updated_at = ?
                WHERE ticker = ?
            """, (next_cursor, old, new, status,
                  datetime.now(timezone.utc).isoformat(), ticker))
            conn.commit()

            mark = " done" if status == "done" else ""
            print(f"{ticker} +{new} oldest {old[:10] if old else '?'}{mark}")


def status(db):
    conn = sqlite3.connect(db)
    setup(conn)
    placeholders = ",".join("?" for _ in TICKERS)
    rows = conn.execute(f"""
        SELECT ticker, status, pages, rows, oldest_seen
        FROM backfill_state WHERE ticker IN ({placeholders}) ORDER BY ticker
    """, TICKERS).fetchall()
    total = 0
    for ticker, st, pages, n, old in rows:
        total += n or 0
        print(f"{ticker:6s} {st:10s} pages {pages or 0:5d} rows {n or 0:7d} oldest {(old or '')[:10]}")
    print(f"total rows (this ticker set) {total}")
    tagged = conn.execute(
        f"SELECT count(*) FROM live_messages WHERE sentiment IS NOT NULL "
        f"AND ticker IN ({placeholders})", TICKERS).fetchone()[0]
    if total:
        print(f"tagged {tagged} ({100 * tagged / total:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="trustlens.db")
    parser.add_argument("--target", default="2023-01-01")
    # 18s matches the documented public API limit of 200 requests per hour per IP
    parser.add_argument("--delay", type=float, default=18.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    if args.status:
        status(args.db)
    else:
        run(args.db, args.target, args.delay, args.timeout, args.max_cycles)