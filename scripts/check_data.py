from pathlib import Path
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "stocktwits.db"

import sqlite3

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

print("Counts by ticker")
for row in cur.execute("SELECT ticker, COUNT(*) FROM messages GROUP BY ticker"):
    print(row)

print("Tagged sentiment percentage")
for row in cur.execute("""
    SELECT ticker,
           SUM(CASE WHEN sentiment IS NOT NULL THEN 1 ELSE 0 END) AS tagged,
           COUNT(*) AS total,
           ROUND(100.0 * SUM(CASE WHEN sentiment IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_tagged
    FROM messages GROUP BY ticker
"""):
    print(row)

print("Missing critical fields:")
cur.execute("SELECT COUNT(*) FROM messages WHERE body IS NULL OR body = ''")
print("Missing body:", cur.fetchone()[0])
cur.execute("SELECT COUNT(*) FROM messages WHERE user_id IS NULL")
print("Missing user_id:", cur.fetchone()[0])

print("Timestamp range")
for row in cur.execute("SELECT ticker, MIN(created_at), MAX(created_at) FROM messages GROUP BY ticker"):
    print(row)

conn.close()