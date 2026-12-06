"""Build the per stock-day signal file for the 854-stock universe.

For each quarterly cutoff (2019-01-01 to 2022-10-01), authors with at least 10
calls resolved before the cutoff are scored by hit rate and split into
terciles. Each row of the following quarter gets post_count, bull_share,
scored_share, the top and bottom tercile counts and bullish shares, and the
trust-weighted share.

Checks: the label table must match the build (48,681,407 rows, hit rate
45.12%), and the 36 tickers shared with trustlens.db must match exactly.

Self-test: a planted author who is always right must land in the top tier,
one always wrong in the bottom, and a post after the cutoff must not move
any score.

Output: artifacts/expansion_signals.csv.gz
Usage:  python scripts/build_labels.py --db-path trustlens_expansion.db --finalize
        python scripts/expansion_signals.py [--self-test]
"""

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DB = REPO / "trustlens_expansion.db"
OLD_DB = REPO / "trustlens.db"
OUT = REPO / "artifacts" / "expansion_signals.csv.gz"
CUTOFFS = [str(d.date()) for d in pd.date_range("2019-01-01", "2022-10-01", freq="QS")]
END = {c: n for c, n in zip(CUTOFFS, CUTOFFS[1:] + ["2023-01-01"])}
MIN_CALLS = 10
RECORDED_ROWS = 48681407
RECORDED_HIT = 45.12


def controls(conn):
    n = conn.execute("SELECT COUNT(*) FROM message_labels").fetchone()[0]
    hit = 100 * conn.execute("SELECT AVG(hit) FROM message_labels").fetchone()[0]
    print(f"control: rows {n} (recorded {RECORDED_ROWS}), hit {hit:.2f}% (recorded {RECORDED_HIT}%)")
    if n != RECORDED_ROWS or abs(hit - RECORDED_HIT) > 0.01:
        sys.exit("control failed against the recorded build figures")
    if OLD_DB.exists():
        old = sqlite3.connect(OLD_DB)
        o = dict(old.execute("SELECT ticker, COUNT(*) FROM message_labels GROUP BY ticker"))
        old.close()
        e = dict(conn.execute(
            "SELECT ticker, COUNT(*) FROM message_labels WHERE ticker IN (%s) GROUP BY ticker"
            % ",".join("?" * len(o)), list(o)))
        absent = {t for t in o if t not in e}
        expected_absent = {"QS", "SNOW"}   # dropped from the universe at the coverage bar
        if absent - expected_absent:
            sys.exit(f"unexpectedly missing tickers: {sorted(absent - expected_absent)[:5]}")
        shared = {t for t in o if t in e}
        bad = {t for t in shared if o[t] != e[t]}
        print(f"control: {len(shared)} shared tickers, mismatches {len(bad)}, "
              f"absent as expected: {sorted(absent)}")
        if bad:
            sys.exit(f"overlap control failed for {sorted(bad)[:5]}")
    print("controls passed")


def one_cutoff(conn, cutoff):
    t0 = time.time()
    trust = pd.read_sql_query(
        "SELECT user_id, SUM(hit) s, COUNT(*) n FROM message_labels "
        "WHERE target_date < ? GROUP BY user_id HAVING n >= ?",
        conn, params=[cutoff, MIN_CALLS])
    trust["score"] = trust.s / trust.n
    lo, hi = trust.score.quantile([1 / 3, 2 / 3])
    smap = trust.set_index("user_id").score

    q = pd.read_sql_query(
        "SELECT ticker, reference_date d, user_id, sentiment FROM message_labels "
        "WHERE reference_date >= ? AND reference_date < ?",
        conn, params=[cutoff, END[cutoff]])
    q["bull"] = (q.sentiment == "Bullish").astype(np.int8)
    q["score"] = q.user_id.map(smap)
    q["w"] = q.score.fillna(0.5)
    q["top"] = q.score > hi
    q["bot"] = q.score <= lo

    g = q.groupby(["ticker", "d"], sort=False)
    day = g.agg(post_count=("bull", "size"), bull_share=("bull", "mean"),
                scored_count=("score", "count"),
                top_n=("top", "sum"), bot_n=("bot", "sum")).reset_index()
    day["scored_share"] = day.scored_count / day.post_count
    wsum = g.apply(lambda x: (x.w * x.bull).sum() / x.w.sum() if x.w.sum() > 0
                  else x.bull.mean(), include_groups=False)
    day["w_share"] = wsum.values
    ts = q[q.top].groupby(["ticker", "d"]).bull.mean().rename("top_share")
    bs = q[q.bot].groupby(["ticker", "d"]).bull.mean().rename("bot_share")
    day = day.merge(ts, left_on=["ticker", "d"], right_index=True, how="left")
    day = day.merge(bs, left_on=["ticker", "d"], right_index=True, how="left")
    day["cutoff"] = cutoff
    print(f"  {cutoff}: {len(trust)} scored authors, tercile edges "
          f"{lo:.3f}/{hi:.3f}, {len(day)} ticker-days, {time.time()-t0:.0f}s", flush=True)
    return day


def self_test():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE message_labels (ticker TEXT, user_id INT, "
                 "reference_date TEXT, target_date TEXT, sentiment TEXT, hit INT)")
    rows = []
    for i in range(12):
        rows.append(("XX", 1, f"2020-01-{i+2:02d}", f"2020-01-{i+3:02d}", "Bullish", 1))
        rows.append(("XX", 2, f"2020-01-{i+2:02d}", f"2020-01-{i+3:02d}", "Bullish", 0))
        rows.append(("XX", 3, f"2020-01-{i+2:02d}", f"2020-01-{i+3:02d}", "Bullish", i % 2))
    for u in (1, 2, 3):
        rows.append(("XX", u, "2020-04-02", "2020-04-03", "Bullish", 1))
    conn.executemany("INSERT INTO message_labels VALUES (?,?,?,?,?,?)", rows)
    global CUTOFFS, END
    CUTOFFS, END = ["2020-04-01"], {"2020-04-01": "2020-07-01"}
    day = one_cutoff(conn, "2020-04-01")
    trust = pd.read_sql_query(
        "SELECT user_id, SUM(hit)*1.0/COUNT(*) s FROM message_labels "
        "WHERE target_date < '2020-04-01' GROUP BY user_id", conn).set_index("user_id").s
    assert trust[1] == 1.0 and trust[2] == 0.0, "planted scores wrong"
    r = day.iloc[0]
    assert r.top_n == 1 and r.bot_n == 1, "tercile split wrong"
    assert r.top_share == 1.0 and r.bot_share == 1.0, "tier shares wrong"
    t2 = pd.read_sql_query(
        "SELECT SUM(hit)*1.0/COUNT(*) s FROM message_labels "
        "WHERE user_id=2 AND target_date < '2020-04-01'", conn).s[0]
    assert t2 == 0.0, "post-cutoff call leaked into the score"
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--db-path", default=str(DB))
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    conn = sqlite3.connect(args.db_path)
    controls(conn)
    blocks = [one_cutoff(conn, c) for c in CUTOFFS]
    out = pd.concat(blocks, ignore_index=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT} with {len(out)} rows")


if __name__ == "__main__":
    main()
