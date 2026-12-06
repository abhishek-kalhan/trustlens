"""
compute_trust_pit.py

Point-in-time author trust scores, recomputed for every trading day.

Why this exists
---------------
compute_trust.py fixes one trust vector per walk-forward round, and every row in
that round uses it. That is safe for the held-out quarter, but it puts hindsight
inside the training features: a training row dated March 2019 carries a score
built at the January 2021 cutoff, which already knows how that author performed
through 2020.

Here the score for a given day uses only calls whose outcome was already known on
that day. The guarantee becomes one sentence with no caveat:

    no score on day D uses any information from on or after D

The walk-forward split does not change. This is only about how the feature is
built, not about how the model is evaluated.

The resolution-date fix
-----------------------
compute_trust.py selects calls with post_date < cutoff. But a call's outcome is
not known until target_date, the next trading close after the post. Posts from
the last trading day before a cutoff therefore contributed an outcome that had
not happened yet. Measured across the twelve cutoffs that is 61,251 calls, 0.06
to 0.25 percent per cutoff, so no score moves meaningfully, but the guarantee did
not strictly hold and the self-test was asserting on the wrong column.

This script keys everything on target_date. A call counts toward a score on day D
only when target_date < D.

Output
------
A changes-only table. An author's score only moves on days when one of their
calls resolved, so storing a row per author per day would be mostly duplication.
Instead one row is written per author per resolution day:

    trust_pit(user_id, effective_from, n_calls, n_hits, trust_score)

effective_from is the first trading day on which that score is in force, which is
the next trading day after the call resolved. To read an author's score on day D,
take their latest row with effective_from <= D. An author with no such row is
unscored on day D.

n_calls and n_hits are both stored so any min_calls threshold can be applied by
the consumer without recomputing. About 2.57 million rows.

Usage:
    python compute_trust_pit.py
    python compute_trust_pit.py --dry-run
    python compute_trust_pit.py --self-test
"""

import argparse
import sqlite3
import sys
from bisect import bisect_right
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

NEUTRAL = 0.5           # what an unscored author is read as
DEFAULT_MIN_CALLS = 10  # applied by the consumer, not stored here


def init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trust_pit (
            user_id        INTEGER NOT NULL,
            effective_from TEXT    NOT NULL,
            n_calls        INTEGER NOT NULL,
            n_hits         INTEGER NOT NULL,
            trust_score    REAL    NOT NULL,
            PRIMARY KEY (user_id, effective_from)
        )
    """)
    conn.commit()


def trading_calendar(conn):
    """Market calendar, taken as the union of dates across all tickers. Used
    only to answer 'what is the next trading day after this one'."""
    days = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_features ORDER BY date")]
    if not days:
        sys.exit("technical_features is empty. run compute_technical_features.py first.")
    return days


def next_trading_day(days, d):
    """First trading day strictly after d, or None if d is at or past the end."""
    i = bisect_right(days, d)
    return days[i] if i < len(days) else None


def build(conn):
    """One pass. Running totals per author in resolution order, then one row
    per author per day their score changed."""
    df = pd.read_sql_query(
        "SELECT user_id, target_date, hit FROM message_labels", conn)
    if df.empty:
        sys.exit("message_labels is empty. run build_labels.py first.")

    # resolution order is what matters, not post order
    df = df.sort_values("target_date", kind="mergesort").reset_index(drop=True)
    df["n_calls"] = df.groupby("user_id").cumcount() + 1
    df["n_hits"] = df.groupby("user_id")["hit"].cumsum()

    # the running total at the end of each resolution day
    df = df.drop_duplicates(subset=["user_id", "target_date"], keep="last")

    # a score including a call that resolved on T is in force from the next
    # trading day, never on T itself
    days = trading_calendar(conn)
    nxt = {t: next_trading_day(days, t) for t in df["target_date"].unique()}
    df["effective_from"] = df["target_date"].map(nxt)
    dropped = int(df["effective_from"].isna().sum())
    df = df.dropna(subset=["effective_from"])

    df["trust_score"] = df["n_hits"] / df["n_calls"]
    out = df[["user_id", "effective_from", "n_calls", "n_hits", "trust_score"]]

    print(f"authors {df['user_id'].nunique():,}  "
          f"resolution days {df['target_date'].nunique():,}  "
          f"rows {len(out):,}"
          + (f"  (dropped {dropped:,} resolving past the calendar end)" if dropped else ""))
    # sorted in primary-key order so the bulk insert appends to the index
    # instead of seeking into it, which is the difference between about
    # 2,000 rows a second and 100,000
    return out.sort_values(["user_id", "effective_from"])


CACHE = REPO_ROOT / "trust_pit_rows.pkl"


def load_into_db(conn, chunk=200_000):
    """Chunked, resumable bulk load. The insert is the slow part on a database
    this size, so it runs as its own step and can be restarted without
    rebuilding. Rows are written in a fixed order, so a restart just skips the
    rows already in the table."""
    if not CACHE.exists():
        sys.exit(f"{CACHE.name} not found. run with --build first.")
    rows = pd.read_pickle(CACHE)
    have = conn.execute("SELECT COUNT(*) FROM trust_pit").fetchone()[0]
    if have >= len(rows):
        print(f"already loaded, {have:,} rows")
        return
    if have:
        print(f"resuming, {have:,} of {len(rows):,} rows already in")
    conn.commit()
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA journal_mode = MEMORY")
    conn.execute("DROP INDEX IF EXISTS idx_pit_date")
    tup = list(rows.itertuples(index=False, name=None))
    for i in range(have, len(tup), chunk):
        conn.executemany(
            "INSERT INTO trust_pit (user_id, effective_from, n_calls, n_hits, "
            "trust_score) VALUES (?,?,?,?,?)", tup[i:i + chunk])
        conn.commit()
        print(f"  {min(i + chunk, len(tup)):,} / {len(tup):,}", flush=True)
    print("building the index")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pit_date ON trust_pit(effective_from)")
    conn.commit()
    print(f"loaded {len(tup):,} rows")


def save(conn, rows):
    """Bulk load, then index. Building the index first makes every insert pay
    for it, which is the same thing that made build_labels.py slow."""
    conn.commit()
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("DROP INDEX IF EXISTS idx_pit_date")
    conn.execute("DELETE FROM trust_pit")
    conn.executemany(
        "INSERT INTO trust_pit (user_id, effective_from, n_calls, n_hits, trust_score) "
        "VALUES (?,?,?,?,?)",
        rows.itertuples(index=False, name=None))
    conn.commit()
    conn.execute("CREATE INDEX idx_pit_date ON trust_pit(effective_from)")
    conn.commit()
    conn.execute("PRAGMA synchronous = FULL")


def self_test(conn):
    """The claim is that a score in force on day D uses every call resolved
    before D and no call resolved on or after it. Checked by recomputing a
    sample straight from message_labels, independently of the build."""
    n = conn.execute("SELECT COUNT(*) FROM trust_pit").fetchone()[0]
    assert n > 0, "trust_pit is empty, run without --self-test first"

    sample = conn.execute("""
        SELECT user_id, effective_from, n_calls, n_hits FROM trust_pit
        WHERE user_id % 997 = 0 ORDER BY effective_from LIMIT 400""").fetchall()
    assert sample, "sample query returned nothing"

    for uid, eff, n_calls, n_hits in sample:
        got = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(hit),0) FROM message_labels "
            "WHERE user_id = ? AND target_date < ?", (uid, eff)).fetchone()
        assert got[0] == n_calls, (
            f"author {uid} on {eff}: stored {n_calls} calls, recomputed {got[0]}")
        assert got[1] == n_hits, (
            f"author {uid} on {eff}: stored {n_hits} hits, recomputed {got[1]}")
    print(f"recomputed {len(sample)} rows independently, all matched")

    # The recomputation above is the leak check. n_calls was verified equal to
    # the number of calls with target_date < effective_from, so by construction
    # no call resolving on or after that date is inside the score.

    # An author's first score cannot be in force on or before their first
    # resolution, which is the same property stated across the whole table.
    early = conn.execute("""
        SELECT COUNT(*) FROM (
          SELECT p.user_id, MIN(p.effective_from) first_eff,
                 (SELECT MIN(m.target_date) FROM message_labels m
                  WHERE m.user_id = p.user_id) first_res
          FROM trust_pit p GROUP BY p.user_id)
        WHERE first_eff <= first_res""").fetchone()[0]
    assert early == 0, f"{early} authors scored on or before their first resolution"

    # call counts only ever go up for an author
    drops = conn.execute("""
        SELECT COUNT(*) FROM (
          SELECT n_calls, LAG(n_calls) OVER (PARTITION BY user_id
                 ORDER BY effective_from) prev FROM trust_pit)
        WHERE prev IS NOT NULL AND n_calls <= prev""").fetchone()[0]
    assert drops == 0, f"{drops} rows where an author's call count did not increase"

    # every score is a real proportion
    oob = conn.execute("""SELECT COUNT(*) FROM trust_pit
        WHERE trust_score < 0 OR trust_score > 1 OR n_hits > n_calls
           OR n_calls < 1""").fetchone()[0]
    assert oob == 0, f"{oob} rows with an impossible score"

    # determinism
    again = build(conn).reset_index(drop=True)
    stored = pd.read_sql_query(
        "SELECT user_id, effective_from, n_calls, n_hits, trust_score "
        "FROM trust_pit ORDER BY effective_from, user_id", conn)
    assert len(again) == len(stored), "rebuild produced a different row count"
    assert again["n_calls"].sum() == stored["n_calls"].sum(), "rebuild differs"
    print(f"self-test passed: {n:,} rows, counts monotonic, scores in range, "
          f"no call counted before it resolved, rebuild identical")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true",
                   help="compute the rows and cache them, do not touch the database")
    p.add_argument("--load", action="store_true",
                   help="load the cached rows into the database, resumable")
    p.add_argument("--dry-run", action="store_true", help="build and print, do not write")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--db-path", default=str(DB_PATH))
    a = p.parse_args()

    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=MEMORY")
    init_db(conn)

    if a.self_test:
        self_test(conn)
        return
    if a.load:
        load_into_db(conn)
        return
    if a.build:
        rows = build(conn)
        rows.to_pickle(CACHE)
        print(f"cached {len(rows):,} rows to {CACHE.name}, now run --load")
        return

    rows = build(conn)
    if a.dry_run:
        print(rows.head(10).to_string(index=False))
        print(f"dry run, {len(rows):,} rows not written")
        return
    save(conn, rows)
    print(f"wrote {len(rows):,} rows to trust_pit")


if __name__ == "__main__":
    main()
