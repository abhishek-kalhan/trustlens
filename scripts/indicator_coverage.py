# inspect_db.py
# import sqlite3, os

# DB_PATH = "data/trustlens.db"

# print(f"{DB_PATH} -> exists={os.path.exists(DB_PATH)}, "
#       f"size={os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0} bytes\n")

# con = sqlite3.connect(DB_PATH)
# cur = con.cursor()
# tables = [r[0] for r in cur.execute(
#     "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]

# if not tables:
#     print("No tables. Wrong database file.")
# for t in tables:
#     n = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
#     cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')]
#     print(f"{t}  ({n:,} rows)\n  {cols}\n")
# con.close()



import sqlite3
import pandas as pd

DB_PATH = "trustlens.db"
TABLE = "technical_features"
INDICATORS = ["ma_50", "ma_100", "ma_200", "volume", "volatility", "volatility_20d", "rsi_14", "macd_hist"]

con = sqlite3.connect(DB_PATH)
df = pd.read_sql(f"SELECT * FROM {TABLE}", con, parse_dates=["date"])
con.close()

indicators = [c for c in INDICATORS if c in df.columns]
missing = set(INDICATORS) - set(indicators)
if missing:
    print(f"Not in {TABLE}, skipped: {sorted(missing)}\n")

rows = []
for ticker, g in df.groupby("ticker"):
    g = g.sort_values("date")
    row = {
        "ticker": ticker,
        "first_row": g["date"].min().date(),
        "last_row": g["date"].max().date(),
        "n_rows": len(g),
    }
    for col in indicators:
        ok = g.loc[g[col].notna(), "date"]
        if ok.empty:
            row[col] = None
            row[f"{col}_lost"] = len(g)
        else:
            row[col] = ok.min().date()
            row[f"{col}_lost"] = int((g["date"] < ok.min()).sum())
    rows.append(row)

out = pd.DataFrame(rows).sort_values("ticker")
pd.set_option("display.width", 200, "display.max_columns", 50)
print(out.to_string(index=False))
out.to_csv("indicator_coverage.csv", index=False)