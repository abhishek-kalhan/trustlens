"""Everybody's average call accuracy per test quarter (all calls, equal weight).

Read-only. Prints quarter, number of calls, and percent of calls that were hits,
for 2019-2022, from trustlens_expansion.db. Companion reference line for the
H1 decile table (top tenth vs everyone vs bottom tenth).
"""
import sqlite3, os

db = os.path.join(os.path.dirname(__file__), "..", "trustlens_expansion.db")
conn = sqlite3.connect(f"file:{os.path.abspath(db)}?mode=ro", uri=True)

q = """
SELECT substr(post_date,1,4) || '-Q' || ((CAST(substr(post_date,6,2) AS INT)+2)/3) AS quarter,
       COUNT(*) AS calls,
       ROUND(AVG(hit)*100, 2) AS pct_hits
FROM message_labels
WHERE post_date >= '2019-01-01'
GROUP BY quarter
ORDER BY quarter
"""
rows = list(conn.execute(q))
print(f"{'quarter':<9}{'calls':>12}{'pct_hits':>10}")
for r in rows:
    print(f"{r[0]:<9}{r[1]:>12}{r[2]:>10}")
print(f"{'TOTAL':<9}{sum(r[1] for r in rows):>12}")
