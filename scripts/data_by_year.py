"""Descriptive table of the graded calls by year, for the thesis data section.

Control: calls posted in 2019 through 2022 must sum to the recorded
44,412,126 (the test-quarter call count in h1_at_scale.csv's log and the
thesis) before anything is written.
Output: artifacts/data_by_year.csv.
"""
import sqlite3
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
DB = REPO / "trustlens_expansion.db"
CHUNK = 5_000_000
RECORDED_TEST_CALLS = 44_412_126

conn = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
max_rowid = conn.execute("SELECT MAX(rowid) FROM message_labels").fetchone()[0]
parts = []
for a in range(0, max_rowid, CHUNK):
    parts.append(pd.read_sql_query(
        "SELECT substr(post_date,1,4) y, user_id, "
        "SUM(CASE WHEN sentiment='Bullish' THEN 1 ELSE 0 END) bull, "
        "SUM(hit) hits, COUNT(*) n "
        "FROM message_labels WHERE rowid > ? AND rowid <= ? "
        "GROUP BY y, user_id", conn, params=[a, a + CHUNK]))
d = pd.concat(parts).groupby(["y", "user_id"], as_index=False)[["bull", "hits", "n"]].sum()

test_total = int(d[d.y.isin(["2019", "2020", "2021", "2022"])].n.sum())
print(f"control: 2019-2022 calls {test_total}, recorded {RECORDED_TEST_CALLS}")
assert test_total == RECORDED_TEST_CALLS, "control failed, writing nothing"

rows = []
for y, g in d.groupby("y"):
    rows.append(dict(year=y, calls=int(g.n.sum()), authors=len(g),
                     bullish_share=round(g.bull.sum() / g.n.sum(), 4),
                     hit_rate=round(g.hits.sum() / g.n.sum(), 4)))
out = pd.DataFrame(rows)
out.to_csv(ART / "data_by_year.csv", index=False)
print(out.to_string(index=False))
