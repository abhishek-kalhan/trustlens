# empty_day_check.py
# Counts trading days with no tagged posts, per ticker, over the evaluation window.

import sqlite3
import pandas as pd

DB_PATH = "trustlens.db"
START, END = "2020-01-01", "2022-12-31"

con = sqlite3.connect(DB_PATH)

px = pd.read_sql(
    "SELECT ticker, date FROM technical_features WHERE date BETWEEN ? AND ?",
    con, params=(START, END))

posts = pd.read_sql(
    "SELECT ticker, reference_date AS date, COUNT(*) AS n_posts "
    "FROM message_labels WHERE reference_date BETWEEN ? AND ? "
    "GROUP BY ticker, reference_date",
    con, params=(START, END))
con.close()

df = px.merge(posts, on=["ticker", "date"], how="left")
df["n_posts"] = df["n_posts"].fillna(0).astype(int)

rows = []
for ticker, g in df.groupby("ticker"):
    g = g.sort_values("date")
    empty = g["n_posts"] == 0
    # longest consecutive run of empty days
    run = longest = 0
    for v in empty:
        run = run + 1 if v else 0
        longest = max(longest, run)
    rows.append({
        "ticker": ticker,
        "trading_days": len(g),
        "empty_days": int(empty.sum()),
        "empty_pct": round(100 * empty.mean(), 1),
        "longest_gap": longest,
        "median_posts": int(g["n_posts"].median()),
        "p10_posts": int(g["n_posts"].quantile(0.10)),
    })

out = pd.DataFrame(rows).sort_values("empty_pct", ascending=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
out.to_csv("empty_day_coverage.csv", index=False)

tot = df["n_posts"] == 0
print(f"\npooled: {int(tot.sum()):,} of {len(df):,} ticker-days empty "
      f"({100 * tot.mean():.1f} percent)")