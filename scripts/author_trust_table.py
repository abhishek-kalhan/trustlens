"""Author trust score distribution at the final cutoff, for the thesis table.

Control: the scored-author count must reproduce h1_at_scale.csv's
scored_authors at the same cutoff before anything new is written.
Output: artifacts/author_trust_table.csv (one metric per row).
"""
import sqlite3
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
DB = REPO / "trustlens_expansion.db"
CUTOFF = "2022-10-01"
CHUNK = 5_000_000
MIN_CALLS = 10

conn = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
max_rowid = conn.execute("SELECT MAX(rowid) FROM message_labels").fetchone()[0]
parts = []
for a in range(0, max_rowid, CHUNK):
    parts.append(pd.read_sql_query(
        "SELECT user_id, SUM(hit) s, COUNT(*) n FROM message_labels "
        "WHERE rowid > ? AND rowid <= ? AND target_date < ? GROUP BY user_id",
        conn, params=[a, a + CHUNK, CUTOFF]))
t = pd.concat(parts).groupby("user_id", as_index=False)[["s", "n"]].sum()
t = t[t.n >= MIN_CALLS].copy()
t["score"] = t.s / t.n

# Control: reproduce h1_at_scale.csv's recorded scored_authors under ITS OWN
# definition (calls POSTED before the cutoff). The table below instead uses the
# pipeline's definition (calls RESOLVED before the cutoff, target_date), the
# score the spread is built from, so the two counts differ slightly by design.
cparts = []
for a in range(0, max_rowid, CHUNK):
    cparts.append(pd.read_sql_query(
        "SELECT user_id, COUNT(*) n FROM message_labels "
        "WHERE rowid > ? AND rowid <= ? AND post_date < ? GROUP BY user_id",
        conn, params=[a, a + CHUNK, CUTOFF]))
ct = pd.concat(cparts).groupby("user_id", as_index=False)["n"].sum()
ctrl_n = int((ct.n >= MIN_CALLS).sum())
h1 = pd.read_csv(ART / "h1_at_scale.csv")
rec = h1[(h1.scope == "all 854") & (h1.bins == "deciles") & (h1.cutoff == CUTOFF)]
rec_n = int(rec.scored_authors.iloc[0])
print(f"control (post_date basis): recomputed {ctrl_n}, recorded {rec_n}")
assert ctrl_n == rec_n, "control failed, writing nothing"
print(f"pipeline basis (target_date): {len(t)} scored authors")

lo, hi = t.score.quantile([1 / 3, 2 / 3])
un = t[t.score <= lo]; mid = t[(t.score > lo) & (t.score < hi)]; tr = t[t.score >= hi]
big = t[t.n >= 100]
bi = big.loc[big.score.idxmax()]; wi = big.loc[big.score.idxmin()]
rows = [
    ("cutoff", CUTOFF),
    ("scored_authors_min10_calls", len(t)),
    ("median_resolved_calls", t.n.median()),
    ("tercile_edge_lo", round(lo, 4)),
    ("tercile_edge_hi", round(hi, 4)),
    ("mean_score_untrusted_third", round(un.score.mean(), 4)),
    ("mean_score_middle_third", round(mid.score.mean(), 4)),
    ("mean_score_trusted_third", round(tr.score.mean(), 4)),
    ("count_untrusted_third", len(un)),
    ("count_middle_third", len(mid)),
    ("count_trusted_third", len(tr)),
    ("min_score", round(t.score.min(), 4)),
    ("max_score", round(t.score.max(), 4)),
    ("authors_at_score_1", int((t.score == 1).sum())),
    ("authors_at_score_0", int((t.score == 0).sum())),
    ("authors_with_100plus_calls", len(big)),
    ("best_score_100plus_calls", round(bi.score, 4)),
    ("best_100plus_n_calls", int(bi.n)),
    ("worst_score_100plus_calls", round(wi.score, 4)),
    ("worst_100plus_n_calls", int(wi.n)),
]
# distinct posting days behind the best and worst 100-plus-call scores, since
# the every-post-counts convention lets repeats inflate call counts
for tag, uid in (("best", bi.user_id), ("worst", wi.user_id)):
    d = conn.execute(
        "SELECT COUNT(DISTINCT post_date), COUNT(DISTINCT ticker) FROM message_labels "
        "WHERE user_id = ? AND target_date < ?", [uid, CUTOFF]).fetchone()
    rows.append((f"{tag}_100plus_distinct_days", int(d[0])))
    rows.append((f"{tag}_100plus_distinct_tickers", int(d[1])))
out = pd.DataFrame(rows, columns=["metric", "value"])
out.to_csv(ART / "author_trust_table.csv", index=False)
print(out.to_string(index=False))
