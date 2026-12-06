import sqlite3
import sys

TICKERS = ["WMT", "BAC", "XOM", "MRNA", "BA", "META", "TSLA", "AAPL"]

db = sys.argv[1] if len(sys.argv) > 1 else "trustlens.db"
out = sys.argv[2] if len(sys.argv) > 2 else "cursors.sql"

conn = sqlite3.connect(db)
placeholders = ",".join("?" for _ in TICKERS)
rows = conn.execute(f"""
    SELECT ticker, cursor, oldest_seen, pages, rows, status, updated_at
    FROM backfill_state WHERE ticker IN ({placeholders}) ORDER BY ticker
""", TICKERS).fetchall()

lines = [
    "CREATE TABLE IF NOT EXISTS backfill_state (",
    "    ticker TEXT PRIMARY KEY, cursor INTEGER, oldest_seen TEXT,",
    "    pages INTEGER DEFAULT 0, rows INTEGER DEFAULT 0,",
    "    status TEXT DEFAULT 'active', updated_at TEXT);",
]

for t, cur, old, pages, n, st, upd in rows:
    def q(v):
        return "NULL" if v is None else f"'{v}'" if isinstance(v, str) else str(v)
    lines.append(f"INSERT OR REPLACE INTO backfill_state VALUES "
                  f"({q(t)}, {q(cur)}, {q(old)}, {pages or 0}, {n or 0}, {q(st)}, {q(upd)});")

# explicit utf-8, no BOM, unix line endings - writing directly avoids PowerShell's
# '>' redirection defaulting to UTF-16LE, which sqlite3 on Linux cannot parse
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print(f"{len(rows)} of {len(TICKERS)} expected tickers found, written to {out}")