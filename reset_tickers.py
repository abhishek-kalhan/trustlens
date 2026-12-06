import sqlite3
import sys

tickers = sys.argv[1:] or ["BA", "WMT", "XOM"]
conn = sqlite3.connect("trustlens.db")
placeholders = ",".join("?" for _ in tickers)
conn.execute(
    f"UPDATE backfill_state SET status='active', cursor=NULL WHERE ticker IN ({placeholders})",
    tickers,
)
conn.commit()
print(f"reset: {', '.join(tickers)}")