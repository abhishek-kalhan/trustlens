#!/usr/bin/env python3
"""Add a 20 trading day target to model_features, in place.

Why this exists as its own script
---------------------------------
The project's one strong, repeatedly confirmed result is at a 20 day horizon:
the plain crowd on high attention days, AUC 0.4475, p = 0.003. Every one of the
8,228 model runs on record is at 1 or 3 days. So no model has ever been fitted
at the horizon where the data actually has a signal, and the reason is mundane:
model_features has a `target` column and a `target_3d` column and nothing else,
so build_sequences.TARGET_COL only knows those two.

Everything else in the harness is already horizon general. build_round keys the
train and test split on `res`, the day a label resolves, and `res` is computed
as calendar[row + horizon]. Widening the horizon moves `res` forward on its own
and the boundary rule keeps holding. The only missing piece is the column.

Why not just rerun build_features.py
------------------------------------
build_features.py does `DELETE FROM model_features WHERE min_calls = ?` and then
appends a freshly computed table. It is idempotent in principle and it would
produce the new column. But it also rewrites `target`, `target_3d` and all
twenty feature columns of the registered model input table, and those rows are
what every result on record was measured on. Rewriting them to gain one column
risks the whole input table on the chance that something upstream has moved
since, for no benefit.

This script only ever writes `target_20d`. It reads the other columns and
verifies they did not change, and it refuses to continue if they did.

What the target is
------------------
Identical convention to `target` and `target_3d`: 1 if the close 20 trading days
ahead is strictly higher than today's close, else 0, and NULL where the future
close is not in the data. Strictly higher means a tie counts as down, which is
the same convention the author labels use, so the model target and the author
labels can never disagree about what a flat day means.

Nullable on purpose. Requiring it would drop the last 20 trading days of every
ticker, and those rows carry perfectly good 1 day and 3 day labels.

The cost of a 20 day horizon, stated here because it is easy to forget
---------------------------------------------------------------------
Consecutive daily rows at a 20 day horizon share 19 of their 20 days, so the
labels overlap heavily and the effective sample is far smaller than the row
count suggests. The results log already counts this for the raw feature tests:
37 independent periods at 20 days against 756 at one day. A test quarter is
about 63 trading days, which is about 3 independent 20 day periods per ticker.

**So a per ticker model at this horizon is fitting on roughly 3 independent
outcomes per quarter and should not be believed.** Use --unit pooled or
--unit per_sector when training at 20 days. This script prints the relevant
counts at the end so the decision is made on numbers.

Usage
-----
    python scripts/add_target_20d.py --self-test     # no database needed
    python scripts/add_target_20d.py --dry-run       # report, write nothing
    python scripts/add_target_20d.py                 # add the column
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

HORIZON = 20
TARGET = f"target_{HORIZON}d"

# Columns that must be byte identical before and after. Everything in
# model_features except the one column being added.
FROZEN = ["ticker", "date", "min_calls", "close",
          "f_ma50", "f_ma100", "f_volume", "f_volatility", "f_rsi", "f_macd",
          "signal_unweighted", "signal_exp", "signal_top", "signal_bot",
          "spread_top_bot", "log_posts", "log_n_top", "log_n_bot",
          "scored_share", "flag_empty_day", "flag_top_fallback",
          "flag_bot_fallback", "target", "target_3d"]


def compute_target(px, horizon=HORIZON):
    """1 if the close `horizon` trading days ahead is higher, else 0, NaN where
    the future close is not in the data.

    px must be sorted by ticker then date. The shift is taken inside each
    ticker, so one ticker's first days can never borrow another ticker's last
    days. Borrowing across tickers is the most likely way to get this silently wrong.
    """
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = px.groupby("ticker", sort=False)
    ahead = g["close"].shift(-horizon)
    out = (ahead > px["close"]).astype(float)
    out[ahead.isna()] = np.nan
    return out


def frozen_checksum(conn):
    """A checksum over every column this script must not change."""
    cols = [c for c in FROZEN
            if c in {r[1] for r in conn.execute("PRAGMA table_info(model_features)")}]
    df = pd.read_sql_query(
        f"SELECT {', '.join(cols)} FROM model_features "
        "ORDER BY ticker, date, min_calls", conn)
    return len(df), pd.util.hash_pandas_object(df, index=False).sum(), cols


def migrate(conn):
    have = {r[1] for r in conn.execute("PRAGMA table_info(model_features)")}
    if TARGET in have:
        print(f"{TARGET} already exists")
        return False
    conn.execute(f"ALTER TABLE model_features ADD COLUMN {TARGET} INTEGER")
    conn.commit()
    print(f"migrated model_features: added {TARGET}")
    return True


def run(conn, dry_run=False):
    before_n, before_hash, cols = frozen_checksum(conn)
    print(f"model_features: {before_n:,} rows, "
          f"{len(cols)} columns to leave alone")

    # The price history, read in full so the shift is never short at the edges
    # of the feature table's own date range.
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features "
        "ORDER BY ticker, date", conn)
    if px.empty:
        sys.exit("technical_features is empty. run compute_technical_features.py")
    px[TARGET] = compute_target(px)
    print(f"price history: {len(px):,} rows, {px['ticker'].nunique()} tickers, "
          f"{px[TARGET].notna().sum():,} labelled at {HORIZON} days")

    # Independent recomputation, so the column is verified rather than trusted.
    chk = px.copy()
    chk["ahead"] = chk.groupby("ticker", sort=False)["close"].shift(-HORIZON)
    expect = (chk["ahead"] > chk["close"]).astype(float)
    expect[chk["ahead"].isna()] = np.nan
    same = (px[TARGET].fillna(-1) == expect.fillna(-1))
    assert same.all(), f"{(~same).sum()} rows disagree with the recomputation"

    # Per ticker, exactly `horizon` rows at the end must be unlabelled.
    tail = px.groupby("ticker")[TARGET].apply(lambda s: int(s.isna().sum()))
    bad = tail[tail != HORIZON]
    assert bad.empty, (
        f"expected exactly {HORIZON} unlabelled rows per ticker, got "
        f"{bad.to_dict()}")
    print(f"every ticker has exactly {HORIZON} unlabelled rows at its end")

    if dry_run:
        mf = pd.read_sql_query(
            "SELECT ticker, date, min_calls FROM model_features", conn)
        merged = mf.merge(px[["ticker", "date", TARGET]],
                          on=["ticker", "date"], how="left")
        got = merged[TARGET].notna().sum()
        print(f"\nDRY RUN, nothing written.")
        print(f"  would label {got:,} of {len(mf):,} model_features rows "
              f"({100*got/len(mf):.1f}%)")
        print(f"  would leave {len(mf)-got:,} rows NULL at {TARGET}")
        return

    migrate(conn)

    mf = pd.read_sql_query(
        "SELECT ticker, date, min_calls FROM model_features", conn)
    merged = mf.merge(px[["ticker", "date", TARGET]],
                      on=["ticker", "date"], how="left")
    payload = [(None if pd.isna(v) else int(v), t, d, m)
               for v, t, d, m in zip(merged[TARGET], merged["ticker"],
                                     merged["date"], merged["min_calls"])]
    conn.executemany(
        f"UPDATE model_features SET {TARGET} = ? "
        "WHERE ticker = ? AND date = ? AND min_calls = ?", payload)
    conn.commit()

    # Nothing else may have moved.
    after_n, after_hash, _ = frozen_checksum(conn)
    assert after_n == before_n, f"row count changed: {before_n} to {after_n}"
    assert after_hash == before_hash, (
        "a column this script must not touch has changed. The database is in "
        "an unexpected state and the new column should not be trusted.")
    print(f"\n{len(cols)} frozen columns verified unchanged "
          f"(checksum matches on {after_n:,} rows)")

    # Report what the harness will actually see.
    df = pd.read_sql_query(
        f"SELECT ticker, date, min_calls, target, target_3d, {TARGET} "
        "FROM model_features WHERE min_calls = 10", conn)
    lab = df[TARGET].dropna()
    assert lab.isin([0, 1]).all(), f"{TARGET} is not binary"
    print(f"\nat min_calls 10, {len(df):,} rows:")
    for c, name in ((("target"), "1 day"), ("target_3d", "3 day"),
                    (TARGET, f"{HORIZON} day")):
        s = df[c].dropna()
        print(f"  {name:<7} labelled on {len(s):>7,} rows, "
              f"up {100*s.mean():.2f}%")

    per_q = 63 / HORIZON
    print(f"\nIndependent 20 day periods, which is what actually limits this:")
    print(f"  a test quarter is about 63 trading days, so about "
          f"{per_q:.1f} non overlapping outcomes per ticker")
    print(f"  across {df['ticker'].nunique()} tickers that is about "
          f"{per_q * df['ticker'].nunique():.0f} per round")
    print(f"\n  ==> train at 20 days with --unit pooled or --unit per_sector.")
    print(f"      A per ticker fit here has about {per_q:.0f} independent "
          f"outcomes to learn from and cannot be believed.")


def self_test():
    """No database. Plant price series where the answer is known by hand."""
    print("self-test: computing a 20 day target on planted prices\n")

    # Case 1: one ticker rising every day. Every labelled row must be 1, and
    # exactly the last 20 rows must be NULL.
    n = 60
    px = pd.DataFrame({"ticker": ["A"] * n,
                       "date": [f"2020-01-{i+1:02d}" for i in range(n)],
                       "close": np.arange(1.0, n + 1.0)})
    t = compute_target(px)
    assert t.notna().sum() == n - HORIZON, \
        f"expected {n-HORIZON} labelled, got {t.notna().sum()}"
    assert (t.dropna() == 1).all(), "a rising series produced a down label"
    assert t.iloc[-HORIZON:].isna().all(), "the tail is not NULL"
    print(f"  case 1 rising: {int(t.notna().sum())} labelled, all up, "
          f"last {HORIZON} NULL")

    # Case 2: a flat series. Ties count as down under the strict convention,
    # so every labelled row must be 0 rather than NaN or 1.
    flat = pd.DataFrame({"ticker": ["A"] * n,
                         "date": [f"2020-01-{i+1:02d}" for i in range(n)],
                         "close": np.ones(n) * 50.0})
    tf = compute_target(flat)
    assert (tf.dropna() == 0).all(), \
        "a tie was not counted as down, which breaks the label convention"
    print(f"  case 2 flat: all {int(tf.notna().sum())} labelled rows are down, "
          f"so a tie counts as down")

    # Case 3: THE ONE THAT MATTERS. Two tickers, the first falling and the
    # second rising. If the shift leaks across the ticker boundary, the first
    # ticker's last labelled rows pick up the second ticker's prices and come
    # back up instead of down. This is the bug this function exists to catch.
    two = pd.DataFrame({
        "ticker": ["A"] * n + ["B"] * n,
        "date": [f"2020-01-{i+1:02d}" for i in range(n)] * 2,
        "close": list(np.arange(n, 0, -1.0)) + list(np.arange(100.0, 100.0 + n)),
    })
    t2 = compute_target(two)
    a = t2[two["ticker"] == "A"].dropna()
    b = t2[two["ticker"] == "B"].dropna()
    assert (a == 0).all(), \
        "ticker A is falling but produced an up label: the shift leaked " \
        "across the ticker boundary"
    assert (b == 1).all(), "ticker B is rising but produced a down label"
    assert len(a) == len(b) == n - HORIZON
    print(f"  case 3 two tickers: A all down, B all up, "
          f"{len(a)} labelled each, no leak across the boundary")

    # Case 4: prove case 3 can fail. Take the shift WITHOUT grouping, which is
    # the mistake, and show that ticker A then reports up labels.
    naive_ahead = two["close"].shift(-HORIZON)
    naive = (naive_ahead > two["close"]).astype(float)
    naive[naive_ahead.isna()] = np.nan
    a_naive = naive[two["ticker"] == "A"].dropna()
    assert (a_naive == 1).any(), \
        "the ungrouped version was expected to produce a wrong up label, and " \
        "did not, so case 3 is not actually testing anything"
    print(f"  case 4 control: the ungrouped shift gives ticker A "
          f"{int((a_naive == 1).sum())} wrong up labels, so case 3 has teeth")

    # Case 5: a gap in the calendar. The shift counts ROWS, which for a price
    # table means trading days, so a missing calendar day must not change the
    # answer. Dropping a weekend from the dates changes nothing.
    gapped = px.copy()
    gapped["date"] = [f"2020-{1 + i//28:02d}-{(i % 28) + 1:02d}"
                      for i in range(n)]
    tg = compute_target(gapped)
    assert (tg.fillna(-1) == t.fillna(-1)).all(), \
        "the target changed when calendar dates changed, so it is counting " \
        "calendar days somewhere instead of rows"
    print(f"  case 5 calendar gaps: target unchanged, so it counts trading "
          f"days and not calendar days")

    print("\nself-test passed")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true",
                   help="report what would be written, write nothing")
    p.add_argument("--self-test", action="store_true",
                   help="run the planted-data checks, no database needed")
    p.add_argument("--db-path", default=str(DB_PATH))
    a = p.parse_args()

    if a.self_test:
        self_test()
        return

    path = Path(a.db_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    conn = sqlite3.connect(str(path))
    try:
        run(conn, dry_run=a.dry_run)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
