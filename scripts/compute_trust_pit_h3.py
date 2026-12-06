"""
compute_trust_pit_h3.py

T1.1 from the Trust Weighting Improvement Queue: horizon-matched trust.

The problem this fixes
----------------------
compute_trust_pit.py scores an author on whether the stock moved their way by
the NEXT TRADING DAY. The configuration that actually beats the unweighted
baseline predicts THREE trading days ahead. So we rank authors by how well they
call tomorrow, then use that ranking to predict three days out.

This script scores the same authors on the three day outcome instead. Nothing
else changes: same authors, same posts, same tercile rule downstream, same
point-in-time guarantee.

What "three day" means here
---------------------------
Exactly what build_features.py already means by target_3d. reference_date is the
first trading day on or after the post, as build_labels.py defines it. The
outcome is the close three trading days after reference_date, in that ticker's
own calendar. Ties go down, matching build_labels.py.

The point-in-time guarantee, restated
-------------------------------------
    no score in force on day D uses any call whose three day outcome was not
    already known before D

A three day call resolves later than a one day call, so scores come into force
two trading days later than they used to. That is the correct consequence of the
change, not a defect. Coverage is reported so the cost is visible.

A caveat worth recording
------------------------
Three day windows from an author posting on consecutive days overlap, so their
hits are correlated. That does not bias the score, but it does mean n_calls
overstates how much independent evidence an author has provided. It matters for
shrinkage (T1.3), where n_calls sets the prior weight, more than it matters here.

Output
------
trust_pit_h3(user_id, effective_from, n_calls, n_hits, trust_score), the same
shape as trust_pit so aggregate_pit.run(trust_table="trust_pit_h3") consumes it
unchanged. trust_pit itself is never touched.

Usage:
    python compute_trust_pit_h3.py
    python compute_trust_pit_h3.py --self-test
"""

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

HORIZON = 3          # trading days ahead, matching build_features.HORIZON_2ND
TABLE = "trust_pit_h3"


def init_db(conn):
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            user_id        INTEGER NOT NULL,
            effective_from TEXT    NOT NULL,
            n_calls        INTEGER NOT NULL,
            n_hits         INTEGER NOT NULL,
            trust_score    REAL    NOT NULL,
            PRIMARY KEY (user_id, effective_from)
        )
    """)
    conn.commit()


def build_price_shift(conn):
    """One row per (ticker, trading day): the close HORIZON trading days later,
    and the position of that later day in the global calendar.

    The shift is per ticker, in that ticker's own calendar. The calendar index
    is global, the union across tickers, because that is what compute_trust_pit
    uses to answer 'what is the next trading day after this one'.
    """
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features "
        "ORDER BY ticker, date", conn)
    if px.empty:
        sys.exit("technical_features is empty. run compute_technical_features.py first.")

    calendar = np.sort(px["date"].unique())
    cal_idx = {d: i for i, d in enumerate(calendar)}

    g = px.groupby("ticker", sort=False)
    px["close_h"] = g["close"].shift(-HORIZON)
    px["date_h"] = g["date"].shift(-HORIZON)

    px = px.dropna(subset=["close_h", "date_h"])
    # index in the GLOBAL calendar of the day the call resolves
    px["res_idx"] = px["date_h"].map(cal_idx).astype(np.int32)

    out = px[["ticker", "date", "res_idx", "close_h"]]
    print(f"price shift rows {len(out):,}  tickers {px['ticker'].nunique()}  "
          f"calendar days {len(calendar):,}", flush=True)
    return out, calendar


def load_shift_table(conn, shift):
    conn.execute("DROP TABLE IF EXISTS _px_h3")
    conn.execute("""CREATE TABLE _px_h3 (
        ticker TEXT NOT NULL, date TEXT NOT NULL,
        res_idx INTEGER NOT NULL, close_h REAL NOT NULL,
        PRIMARY KEY (ticker, date))""")
    conn.executemany("INSERT INTO _px_h3 VALUES (?,?,?,?)",
                     shift.itertuples(index=False, name=None))
    conn.commit()


def calls(conn):
    """Every labelled call, re-scored on the three day outcome.

    The join happens in SQLite and returns integers only. Pulling seven million
    date strings into pandas is what makes the obvious version run out of
    memory, so the resolution day comes back as a calendar index instead.
    """
    t = time.time()
    df = pd.read_sql_query("""
        SELECT m.user_id                                   AS user_id,
               p.res_idx                                   AS res_idx,
               CASE WHEN (m.sentiment = 'Bullish')
                       = (p.close_h > m.reference_close)
                    THEN 1 ELSE 0 END                      AS hit
        FROM message_labels m
        JOIN _px_h3 p ON p.ticker = m.ticker AND p.date = m.reference_date
    """, conn)
    if df.empty:
        sys.exit("the join returned nothing. is message_labels populated?")
    df["user_id"] = df["user_id"].astype(np.int64)
    df["res_idx"] = df["res_idx"].astype(np.int32)
    df["hit"] = df["hit"].astype(np.int8)
    print(f"re-scored calls {len(df):,}  hit rate {df['hit'].mean():.4f}  "
          f"({time.time()-t:.0f}s)", flush=True)
    return df


def build(conn, calendar):
    df = calls(conn)

    # resolution order is what matters, not post order
    df = df.sort_values("res_idx", kind="mergesort").reset_index(drop=True)
    df["n_calls"] = df.groupby("user_id").cumcount() + 1
    df["n_hits"] = df.groupby("user_id")["hit"].cumsum()

    # the running total at the end of each resolution day
    df = df.drop_duplicates(subset=["user_id", "res_idx"], keep="last")

    # a score including a call that resolved on day i is in force from i+1,
    # never on i itself
    eff = df["res_idx"].to_numpy() + 1
    keep = eff < len(calendar)
    dropped = int((~keep).sum())
    df = df[keep]
    df = df.assign(effective_from=calendar[eff[keep]])

    df["trust_score"] = df["n_hits"] / df["n_calls"]
    out = df[["user_id", "effective_from", "n_calls", "n_hits", "trust_score"]]

    print(f"authors {df['user_id'].nunique():,}  rows {len(out):,}"
          + (f"  (dropped {dropped:,} resolving past the calendar end)"
             if dropped else ""), flush=True)
    return out.sort_values(["user_id", "effective_from"])


def save(conn, rows, chunk=200_000):
    conn.commit()
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA journal_mode = MEMORY")
    conn.execute(f"DROP INDEX IF EXISTS idx_pit_h3_date")
    conn.execute(f"DELETE FROM {TABLE}")
    conn.commit()
    tup = list(rows.itertuples(index=False, name=None))
    for i in range(0, len(tup), chunk):
        conn.executemany(
            f"INSERT INTO {TABLE} (user_id, effective_from, n_calls, n_hits, "
            f"trust_score) VALUES (?,?,?,?,?)", tup[i:i + chunk])
        conn.commit()
        print(f"  {min(i+chunk, len(tup)):,} / {len(tup):,}", flush=True)
    conn.execute(f"CREATE INDEX idx_pit_h3_date ON {TABLE}(effective_from)")
    conn.commit()
    conn.execute("PRAGMA synchronous = FULL")
    print(f"wrote {len(tup):,} rows to {TABLE}", flush=True)


def self_test(conn):
    """The claim: a score in force on day D counts every call that resolved
    before D and no call that resolved on or after it. Checked by recomputing
    a sample straight from message_labels joined to the price shift, with no
    reference to how the table was built."""
    n = conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    assert n > 0, f"{TABLE} is empty, run without --self-test first"

    sample = conn.execute(f"""
        SELECT user_id, effective_from, n_calls, n_hits FROM {TABLE}
        WHERE user_id % 997 = 0 ORDER BY effective_from LIMIT 300""").fetchall()
    assert sample, "sample query returned nothing"

    cal = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_features ORDER BY date")]
    cal_idx = {d: i for i, d in enumerate(cal)}

    for uid, eff, n_calls, n_hits in sample:
        # every call of this author that resolved strictly before eff
        got = conn.execute("""
            SELECT COUNT(*), COALESCE(SUM(
                CASE WHEN (m.sentiment='Bullish') = (p.close_h > m.reference_close)
                     THEN 1 ELSE 0 END), 0)
            FROM message_labels m
            JOIN _px_h3 p ON p.ticker = m.ticker AND p.date = m.reference_date
            WHERE m.user_id = ? AND p.res_idx < ?""",
            (uid, cal_idx[eff])).fetchone()
        assert got[0] == n_calls, (
            f"author {uid} on {eff}: stored {n_calls} calls, recomputed {got[0]}")
        assert got[1] == n_hits, (
            f"author {uid} on {eff}: stored {n_hits} hits, recomputed {got[1]}")
    print(f"recomputed {len(sample)} rows independently, all matched")

    # an author's first score cannot be in force on or before their first
    # resolution. Checked on the sampled authors, where the recomputation above
    # already established the call counts.
    for uid, eff, _, _ in sample:
        first_res = conn.execute("""
            SELECT MIN(p.res_idx) FROM message_labels m
            JOIN _px_h3 p ON p.ticker = m.ticker AND p.date = m.reference_date
            WHERE m.user_id = ?""", (uid,)).fetchone()[0]
        assert first_res is not None and cal_idx[eff] > first_res, (
            f"author {uid} scored on {eff}, index {cal_idx[eff]}, at or before "
            f"their first resolution at index {first_res}")
    print(f"no author scored on or before their own first resolution")

    drops = conn.execute(f"""
        SELECT COUNT(*) FROM (
          SELECT n_calls, LAG(n_calls) OVER (PARTITION BY user_id
                 ORDER BY effective_from) prev FROM {TABLE})
        WHERE prev IS NOT NULL AND n_calls <= prev""").fetchone()[0]
    assert drops == 0, f"{drops} rows where an author's call count did not increase"

    oob = conn.execute(f"""SELECT COUNT(*) FROM {TABLE}
        WHERE trust_score < 0 OR trust_score > 1 OR n_hits > n_calls
           OR n_calls < 1""").fetchone()[0]
    assert oob == 0, f"{oob} rows with an impossible score"

    # the horizon really is three days, not one: the h3 table must lag trust_pit
    lag = conn.execute(f"""
        SELECT (SELECT MIN(effective_from) FROM {TABLE}),
               (SELECT MIN(effective_from) FROM trust_pit)""").fetchone()
    assert lag[0] > lag[1], (
        f"h3 scores start at {lag[0]}, no later than the one day table at "
        f"{lag[1]}. the three day outcome should resolve later, so this "
        f"suggests the shift did not apply")

    print(f"self-test passed: {n:,} rows, counts monotonic, scores in range, "
          f"no call counted before it resolved, h3 starts {lag[0]} vs "
          f"one day {lag[1]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--db-path", default=str(DB_PATH))
    a = p.parse_args()

    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-400000")
    init_db(conn)

    if a.self_test:
        self_test(conn)
        return

    shift, calendar = build_price_shift(conn)
    load_shift_table(conn, shift)
    rows = build(conn, calendar)
    save(conn, rows)


if __name__ == "__main__":
    main()
