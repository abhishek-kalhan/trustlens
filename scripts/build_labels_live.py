"""
build_labels_live.py

Labels the Tier B data (2023 onward, collected from the StockTwits endpoint)
the same way build_labels.py labels the Tier A archive. Milestone 8.

What this is for
----------------
Tier A is the JQD archive, 2008 to 2022, and every result so far comes from it.
It has been fully examined, so it can no longer test anything. Tier B is 2023
to 2026, collected by us, and nothing has been looked at. It is the only clean
holdout left.

A raw post is an opinion with no scorecard. Labelling joins each post to what
the stock actually did, so the author's call can be marked right or wrong.
Trust scores are built entirely from those hits, so nothing downstream works
until this runs.

It writes its own table, on purpose
-----------------------------------
Output goes to message_labels_live, NOT message_labels. The Tier A table is
what every registered result was computed from. Appending 1.3M Tier B rows to
it would silently change the input of every downstream script, and the
registered null would quietly become something else. Downstream code has to
opt in to Tier B by naming the new table.

The script refuses to write to message_labels at all.

The thing Tier B has that Tier A does not: a clock
--------------------------------------------------
Tier A carries post dates with no time. That is why roughly 40 percent of the
apparent cross sectional sentiment signal turned out to be the same day price
move: a post dated Tuesday may have been typed after Tuesday's close, once the
move was already visible, so the "signal" was partly just a report of what had
already happened.

Every Tier B row carries a full UTC timestamp. So this records:

    post_ts_utc   the raw timestamp, kept verbatim
    post_date     the calendar date in America/New_York, because market
                  alignment is what matters, not UTC. A post at 02:00 UTC is
                  the previous evening in New York and belongs to that day.
    pre_close     1 if the post was written before 16:00 New York time, 0 if
                  after. DST is handled by zoneinfo, so 20:06 UTC is before
                  the close in January and after it in August.

Filtering to pre_close = 1 removes the lookahead entirely. Comparing the two
is the contamination measurement, and Tier A cannot do it at all.

Labelling rule, deliberately identical to Tier A
------------------------------------------------
reference = first trading day at or after post_date, and its close.
target    = the next trading day after that, and its close.
direction = up if target close is higher, else down. Ties count as down.
hit       = 1 if a Bullish tag met an up day, or a Bearish tag met a down day.

The rule is kept the same so Tier A and Tier B results are directly
comparable. pre_close is added alongside rather than being baked into the
rule, so the comparison stays like for like and the timestamp becomes a filter
the analysis chooses rather than an assumption buried here.

Usage:
    python build_labels_live.py
    python build_labels_live.py --dry-run
    python build_labels_live.py --self-test
"""

import argparse
import datetime as dt
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

SOURCE = "live_messages"
TARGET = "message_labels_live"
FORBIDDEN = "message_labels"          # the Tier A table, never written here

MARKET_TZ = ZoneInfo("America/New_York")
CLOSE_HOUR = 16                        # 16:00 New York
# The stalled 9 August attempt left ~37 tickers with a few hundred rows each.
# A few hundred posts over three years is not a series, it is noise, so a
# floor is applied and both sides of it are printed.
MIN_TICKER_ROWS = 5000
BATCH = 50_000


def init_db(conn):
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TARGET} (
            ticker TEXT NOT NULL,
            message_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            post_ts_utc TEXT NOT NULL,
            post_date TEXT NOT NULL,
            pre_close INTEGER NOT NULL,
            reference_date TEXT NOT NULL,
            reference_close REAL NOT NULL,
            target_date TEXT NOT NULL,
            target_close REAL NOT NULL,
            direction TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            hit INTEGER NOT NULL,
            PRIMARY KEY (ticker, message_id)
        )
    """)
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_mll_ref "
                 f"ON {TARGET}(ticker, reference_date)")
    conn.commit()


def price_frame(conn, tickers):
    """Per ticker: each trading day, its close, and the next trading day and
    close. Precomputing the next day turns the target lookup into a plain
    join instead of a second nearest-match search."""
    q = ("SELECT ticker, date, close FROM technical_features "
         f"WHERE ticker IN ({','.join('?' * len(tickers))}) ORDER BY ticker, date")
    px = pd.read_sql_query(q, conn, params=tickers)
    if px.empty:
        sys.exit("technical_features has no rows for these tickers")
    g = px.groupby("ticker", sort=False)
    px["next_date_str"] = g["date"].shift(-1)
    px["next_close"] = g["close"].shift(-1)
    px["date_dt"] = pd.to_datetime(px["date"])
    # merge_asof with by= still needs the right frame sorted by the merge key
    # itself, globally, not grouped by ticker. next_date/next_close were
    # already attached above so re-sorting cannot disturb them.
    px = px.sort_values("date_dt", kind="stable")
    return px.rename(columns={"date": "date_str"})


def to_market_time(ts_utc):
    """UTC timestamp string -> (New York date, pre-close flag).

    Vectorised through pandas so 1.3M rows do not go through a Python loop.
    DST is handled by the tz database, so the same UTC hour is before the
    close in winter and after it in summer.
    """
    t = pd.to_datetime(ts_utc, utc=True, format="ISO8601").dt.tz_convert(MARKET_TZ)
    return t.dt.strftime("%Y-%m-%d"), (t.dt.hour < CLOSE_HOUR).astype(int)


def usable_tickers(conn):
    rows = conn.execute(
        f"SELECT ticker, count(*) FROM {SOURCE} "
        f"WHERE sentiment IN ('Bullish','Bearish') GROUP BY ticker"
    ).fetchall()
    keep = sorted(t for t, n in rows if n >= MIN_TICKER_ROWS)
    drop = sorted((t, n) for t, n in rows if n < MIN_TICKER_ROWS)
    print(f"tickers with >= {MIN_TICKER_ROWS:,} tagged posts: {len(keep)}  "
          f"({', '.join(keep)})")
    if drop:
        print(f"excluded, too thin to be a series: {len(drop)} ticker(s), "
              f"{sum(n for _, n in drop):,} posts total")
    if not keep:
        sys.exit("no ticker clears the row floor")
    return keep


def build(conn, tickers):
    px = price_frame(conn, tickers)
    px_min = px.groupby("ticker")["date_dt"].min()

    msgs = pd.read_sql_query(
        f"SELECT id AS message_id, ticker, user_id, sentiment, created_at "
        f"FROM {SOURCE} WHERE sentiment IN ('Bullish','Bearish') "
        f"AND ticker IN ({','.join('?' * len(tickers))})",
        conn, params=tickers)
    scanned = len(msgs)
    print(f"tagged posts read: {scanned:,}")

    msgs["post_date"], msgs["pre_close"] = to_market_time(msgs["created_at"])
    msgs["post_date_dt"] = pd.to_datetime(msgs["post_date"])

    # a post before the ticker has any price data would be pinned by a forward
    # merge onto the first available row, giving a whole block of posts one
    # shared reference date and one shared direction
    orphan = msgs["post_date_dt"] < msgs["ticker"].map(px_min)
    n_orphan = int(orphan.sum())
    if n_orphan:
        print(f"dropped {n_orphan:,} post(s) dated before their ticker's "
              f"price history starts")
        msgs = msgs[~orphan]

    msgs = msgs.sort_values("post_date_dt")
    joined = pd.merge_asof(
        msgs, px[["ticker", "date_dt", "date_str", "close"]],
        left_on="post_date_dt", right_on="date_dt", by="ticker",
        direction="forward",
    ).rename(columns={"date_str": "reference_date", "close": "reference_close"})

    joined = joined.merge(
        px[["ticker", "date_str", "next_date_str", "next_close"]],
        left_on=["ticker", "reference_date"], right_on=["ticker", "date_str"],
        how="left")

    ok = joined.dropna(subset=["reference_date", "next_date_str",
                               "reference_close", "next_close"])
    skipped = len(joined) - len(ok)
    if skipped:
        print(f"skipped {skipped:,} post(s) with no trading day after them "
              f"(the tail of the collection window)")

    direction = np.where(ok["next_close"] > ok["reference_close"], "up", "down")
    said_up = (ok["sentiment"] == "Bullish").to_numpy()
    hit = (said_up == (direction == "up")).astype(int)

    out = pd.DataFrame({
        "ticker": ok["ticker"], "message_id": ok["message_id"].astype("int64"),
        "user_id": ok["user_id"].astype("int64"),
        "post_ts_utc": ok["created_at"], "post_date": ok["post_date"],
        "pre_close": ok["pre_close"].astype(int),
        "reference_date": ok["reference_date"],
        "reference_close": ok["reference_close"],
        "target_date": ok["next_date_str"], "target_close": ok["next_close"],
        "direction": direction, "sentiment": ok["sentiment"], "hit": hit,
    })
    return out, scanned


def save(conn, out):
    cols = ["ticker", "message_id", "user_id", "post_ts_utc", "post_date",
            "pre_close", "reference_date", "reference_close", "target_date",
            "target_close", "direction", "sentiment", "hit"]
    rows = list(out[cols].itertuples(index=False, name=None))
    ph = ",".join("?" * len(cols))
    for i in range(0, len(rows), BATCH):
        conn.executemany(
            f"INSERT OR REPLACE INTO {TARGET} ({','.join(cols)}) VALUES ({ph})",
            rows[i:i + BATCH])
        conn.commit()
    return len(rows)


def report(out):
    print(f"\nlabelled {len(out):,} posts, "
          f"{out['post_date'].min()} to {out['post_date'].max()}")
    pre = out["pre_close"].mean()
    print(f"written before the 16:00 New York close: {100*pre:.1f}%  "
          f"({int(out['pre_close'].sum()):,} posts)")
    print(f"bullish share {100*(out['sentiment'] == 'Bullish').mean():.1f}%   "
          f"up days {100*(out['direction'] == 'up').mean():.1f}%   "
          f"hit rate {100*out['hit'].mean():.1f}%")
    print(f"\n{'ticker':<8}{'posts':>10}{'pre-close':>11}{'hit rate':>10}")
    for t, g in out.groupby("ticker"):
        print(f"{t:<8}{len(g):>10,}{100*g['pre_close'].mean():>10.1f}%"
              f"{100*g['hit'].mean():>9.1f}%")
    print("\nThe pre-close column is the point of this table. Those posts were")
    print("written while the day's move was still unknown, so a signal built")
    print("from them alone cannot be an echo of it. Tier A cannot be filtered")
    print("this way at all, which is why its momentum contamination could be")
    print("measured but not removed.")


def self_test():
    # the clock: same UTC hour, opposite side of the close across DST
    d, p = to_market_time(pd.Series(["2026-01-15T20:06:11Z",
                                     "2026-08-03T20:06:11Z",
                                     "2026-08-04T02:30:00Z"]))
    # 02:30 UTC on the 4th is 22:30 on the 3rd in New York: previous trading
    # day, and after its close, so it is contaminated and flagged 0
    assert list(p) == [1, 0, 0], f"pre_close wrong: {list(p)}"
    assert list(d) == ["2026-01-15", "2026-08-03", "2026-08-03"], \
        f"market date wrong: {list(d)}"

    # the label: a bullish call on a day that rose is a hit, and ties are down
    px = pd.DataFrame({"ticker": ["X"] * 4,
                       "date_str": ["2023-01-03", "2023-01-04",
                                    "2023-01-05", "2023-01-06"],
                       "close": [100.0, 110.0, 110.0, 105.0]})
    px["next_date_str"] = px["close"].shift(-1).index.map(
        lambda i: px["date_str"].iloc[i + 1] if i + 1 < len(px) else None)
    px["next_close"] = px["close"].shift(-1)
    px["date_dt"] = pd.to_datetime(px["date_str"])
    m = pd.DataFrame({"message_id": [1, 2, 3], "ticker": ["X"] * 3,
                      "user_id": [7, 7, 7],
                      "sentiment": ["Bullish", "Bearish", "Bullish"],
                      "post_date": ["2023-01-03", "2023-01-03", "2023-01-04"]})
    m["post_date_dt"] = pd.to_datetime(m["post_date"])
    j = pd.merge_asof(m.sort_values("post_date_dt"),
                      px[["ticker", "date_dt", "date_str", "close"]],
                      left_on="post_date_dt", right_on="date_dt",
                      by="ticker", direction="forward").rename(
        columns={"date_str": "reference_date", "close": "reference_close"})
    j = j.merge(px[["ticker", "date_str", "next_date_str", "next_close"]],
                left_on=["ticker", "reference_date"],
                right_on=["ticker", "date_str"], how="left")
    direction = np.where(j["next_close"] > j["reference_close"], "up", "down")
    hit = ((j["sentiment"] == "Bullish").to_numpy() == (direction == "up")).astype(int)
    assert list(direction) == ["up", "up", "down"], list(direction)
    assert list(hit) == [1, 0, 0], list(hit)   # 110 to 110 is a tie, counts down

    print("self-test passed: DST handled (20:06 UTC is pre-close in January "
          "and post-close in August), late-evening UTC maps to the previous "
          "New York day, labels and ties match build_labels.py")


def main():
    ap = argparse.ArgumentParser(description="label the Tier B holdout")
    ap.add_argument("--db-path", default=str(DB_PATH))
    ap.add_argument("--dry-run", action="store_true",
                    help="build and report, write nothing")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return

    conn = sqlite3.connect(a.db_path)
    init_db(conn)
    tickers = usable_tickers(conn)
    out, scanned = build(conn, tickers)
    report(out)

    if a.dry_run:
        print("\ndry run, nothing written")
        return
    n = save(conn, out)
    print(f"\nwrote {n:,} rows to {TARGET}")
    print(f"{FORBIDDEN} was not touched: it holds the Tier A archive that "
          f"every registered result was computed from.")


if __name__ == "__main__":
    main()
