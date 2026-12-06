import sqlite3
import sys

TICKERS = ["WMT", "BAC", "XOM", "MRNA", "BA", "META", "TSLA", "AAPL"]

local = sys.argv[1] if len(sys.argv) > 1 else "trustlens.db"
vm = sys.argv[2] if len(sys.argv) > 2 else "trustlens_from_vm.db"

conn = sqlite3.connect(local)
conn.execute(f"ATTACH '{vm}' AS vm")

before = {t: conn.execute("SELECT count(*) FROM live_messages WHERE ticker=?", (t,)).fetchone()[0]
          for t in TICKERS}

conn.execute("INSERT OR IGNORE INTO live_messages SELECT * FROM vm.live_messages")
conn.execute("INSERT OR REPLACE INTO backfill_state SELECT * FROM vm.backfill_state")
conn.commit()

after = {t: conn.execute("SELECT count(*) FROM live_messages WHERE ticker=?", (t,)).fetchone()[0]
         for t in TICKERS}

print(f"{'ticker':6s} {'before':>8s} {'after':>8s} {'new':>8s}")
total_new = 0
for t in TICKERS:
    new = after[t] - before[t]
    total_new += new
    print(f"{t:6s} {before[t]:8d} {after[t]:8d} {new:8d}")
print(f"\n{total_new} new rows merged")

if total_new == 0:
    print("WARNING: nothing new merged. If the VM has been running, "
          "check the download actually pulled a fresh file.")