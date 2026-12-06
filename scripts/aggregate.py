"""
aggregate.py

Daily per-ticker signal aggregation for the walk-forward rounds.
Milestone 7 (SCRUM-92), task T14.

Specification: "Decision Record - Daily Signal Aggregation", 1 September 2026.

Why this is not a plain trust-weighted mean
-------------------------------------------
The Milestone 7 task list asked for a "trust-weighted mean at min_calls 10,
unscored authors at 0.5". That was built and measured first. It correlates with
the plain unweighted bull share at 0.9989 (AAPL), 0.9974 (DKNG) and 0.9896 (VZ),
so the trust arm and the unweighted arm would be the same series and H2 could
not be tested.

The cause is not that trust scores are flat. At the 2021-01-01 cutoff the top
decile of scored authors averages 0.8048 and the bottom decile 0.1733. But
measured over POSTS rather than authors, trust has mean 0.4948 and sd 0.1184.
Prolific authors accumulate calls and regress toward one half, and prolific
authors are most of the posts, so a weighted mean is taken over a population
concentrated at chance. See scripts/signal_compare.py for the measurement.

Two arms are produced instead, both declared before any model was trained:

  Arm A (primary), trust-tercile. Posts are split into terciles by author trust,
  using boundaries taken over POSTS in the training window, not over authors.
  A third of authors is only about a sixth of posts, because the extreme trust
  scores belong to authors who rarely post.
  The row carries the bull share inside the top and bottom terciles with their
  counts.

  This used to say "no free constant: the tercile split is a stated partition".
  That needs qualifying. The split is declared in advance and is never chosen by
  looking at a result, which is what the claim was for. But three groups is
  still a choice, and the group-count sweep later showed that other counts score
  better in the window used to pick settings and worse out of sample. So the
  honest statement is that the tercile split is pre-declared rather than
  constant-free, and the sweep that tests alternatives is reported next to it
  instead of being used to pick a winner.

  Arm B (secondary), exponential sharpening. w = exp(K * (trust - 0.5)) with
  K fixed at 10. This is a judgment call, in the same class as the lookback of
  20, declared in advance and never swept. A derivation for K was attempted
  (set K so the top decile weighs twice the bottom, giving K near 1.08) and
  rejected on measurement: at that value the signal correlates 0.9997 with the
  unweighted arm.

Centered and signed weighting, w = trust - 0.5, was tested and rejected. It
asserts that below-baseline authors are contrarian indicators on a measured
shortfall of about 1.2 points, and it is unstable where stability matters most:
on VZ the denominator falls to 0.01 on a day with two scored authors.

Trust vector
------------
For round r, every row in that round, training and test alike, uses the trust
vector computed at that round's cutoff. No data at or after the cutoff enters
the scores, and training and test rows are built by an identical process.
Stated limitation: a 2019 training row carries trust that includes how that
author performed through 2020. So there is hindsight inside the training features,
but no leakage into the held-out quarter.

Empty and thin days
-------------------
A trading day with no tagged posts takes the neutral 0.5 with post_count 0.
A tercile with no posts takes the day's unweighted share. Both set a flag
column so the substitution rate is reportable per ticker per round.

Usage:
    python aggregate.py --all-cutoffs
    python aggregate.py --as-of 2021-01-01
    python aggregate.py --as-of 2021-01-01 --dry-run
    python aggregate.py --self-test
"""

import argparse
import math
import sqlite3
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

CUTOFFS = [
    "2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
    "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
    "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
]
# the test quarter for cutoff i ends where cutoff i+1 begins
SPAN_END = {c: n for c, n in zip(CUTOFFS, CUTOFFS[1:] + ["2023-01-01"])}

LABEL_START = "2018-01-01"      # message_labels lower bound
NEUTRAL = 0.5
K_SHARPEN = 10.0                # Arm B, declared, never swept
DEFAULT_MIN_CALLS = 10
GRACE = 90
LAM_PCT = 0                     # no decay, per Milestone 6

# the indicators that must all be present for a day to be usable (ma_200 is
# excluded from model input per the indicator decision record)
INDICATORS = ["ma_50", "ma_100", "volatility_20d", "rsi_14", "macd_hist", "volume"]


def init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_signal (
            cutoff_date        TEXT NOT NULL,
            ticker             TEXT NOT NULL,
            date               TEXT NOT NULL,
            min_calls          INTEGER NOT NULL,
            post_count         INTEGER NOT NULL,
            scored_count       INTEGER NOT NULL,
            scored_share       REAL NOT NULL,
            signal_unweighted  REAL NOT NULL,
            signal_exp         REAL NOT NULL,
            signal_top         REAL NOT NULL,
            signal_bot         REAL NOT NULL,
            n_top              INTEGER NOT NULL,
            n_bot              INTEGER NOT NULL,
            flag_empty_day     INTEGER NOT NULL,
            flag_top_fallback  INTEGER NOT NULL,
            flag_bot_fallback  INTEGER NOT NULL,
            PRIMARY KEY (cutoff_date, ticker, date, min_calls)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ml_ticker_ref "
                 "ON message_labels(ticker, reference_date)")
    conn.commit()


def post_weighted_terciles(rows):
    """Tercile boundaries over POSTS, not authors.

    The split is applied to posts, so it has to be defined on posts. Weighting
    each author by n_calls, their post count in the training window, is exact:
    compute_trust counts calls over the same 38-ticker label set before the same
    cutoff. Measured at the 2021-01-01 cutoff, an author-level split puts only
    15.8 percent of posts in the top tercile and leaves 3.45 percent of test-
    quarter ticker-days with no top-tercile post at all; at 2022-10-01 that rises
    to 21.65 percent. The post-level split roughly halves both.
    """
    ordered = sorted(rows, key=lambda r: r[1])
    total = sum(r[2] for r in ordered)
    marks = (total / 3.0, 2.0 * total / 3.0)
    bounds, run, i = [], 0, 0
    for _, trust, n_calls in ordered:
        run += n_calls
        while i < 2 and run >= marks[i]:
            bounds.append(trust)
            i += 1
        if i == 2:
            break
    while len(bounds) < 2:
        bounds.append(ordered[-1][1])
    return bounds[0], bounds[1]


def load_weights(conn, cutoff, min_calls):
    """Per-author weight and tercile, from trust scores at this cutoff only."""
    rows = conn.execute(
        "SELECT user_id, trust_score, n_calls FROM trust_scores "
        "WHERE cutoff_date=? AND min_calls=? AND grace=? AND lam_pct=?",
        (cutoff, min_calls, GRACE, LAM_PCT)).fetchall()
    if not rows:
        sys.exit(f"no trust scores for cutoff {cutoff} at min_calls {min_calls}. "
                 f"run compute_trust.py first.")
    q_lo, q_hi = post_weighted_terciles(rows)

    conn.execute("DROP TABLE IF EXISTS temp.tw")
    conn.execute("CREATE TEMP TABLE tw (user_id INTEGER PRIMARY KEY, "
                 "w REAL NOT NULL, terc INTEGER NOT NULL)")
    conn.executemany(
        "INSERT INTO temp.tw (user_id, w, terc) VALUES (?,?,?)",
        [(uid,
          math.exp(K_SHARPEN * (t - NEUTRAL)),
          0 if t < q_lo else (2 if t > q_hi else 1))
         for uid, t, _ in rows])
    conn.commit()
    return len(rows), q_lo, q_hi


def trading_days(conn, span_end):
    """Usable trading days per ticker: every selected indicator present, and
    on or after the label start. This is the start-of-series rule."""
    cond = " AND ".join(f"{c} IS NOT NULL" for c in INDICATORS)
    rows = conn.execute(
        f"SELECT ticker, date FROM technical_features "
        f"WHERE {cond} AND date >= ? AND date < ? ORDER BY ticker, date",
        (LABEL_START, span_end)).fetchall()
    cal = {}
    for tk, d in rows:
        cal.setdefault(tk, []).append(d)
    return cal


def aggregate_posts(conn, span_end):
    """One pass over the labels, grouped by ticker and trading day."""
    return conn.execute("""
        SELECT m.ticker,
               m.reference_date,
               COUNT(*),
               SUM(CASE WHEN m.sentiment='Bullish' THEN 1 ELSE 0 END),
               SUM(COALESCE(w.w, 1.0) *
                   (CASE WHEN m.sentiment='Bullish' THEN 1.0 ELSE 0.0 END)),
               SUM(COALESCE(w.w, 1.0)),
               SUM(CASE WHEN w.terc=2 THEN 1 ELSE 0 END),
               SUM(CASE WHEN w.terc=2 AND m.sentiment='Bullish' THEN 1 ELSE 0 END),
               SUM(CASE WHEN w.terc=0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN w.terc=0 AND m.sentiment='Bullish' THEN 1 ELSE 0 END),
               SUM(CASE WHEN w.user_id IS NOT NULL THEN 1 ELSE 0 END)
        FROM message_labels m
        LEFT JOIN temp.tw w ON w.user_id = m.user_id
        WHERE m.reference_date >= ? AND m.reference_date < ?
        GROUP BY m.ticker, m.reference_date
    """, (LABEL_START, span_end)).fetchall()


def build_rows(cutoff, min_calls, calendar, posts):
    by_day = {(r[0], r[1]): r[2:] for r in posts}
    out = []
    for ticker, days in calendar.items():
        for d in days:
            rec = by_day.get((ticker, d))
            if rec is None:
                out.append((cutoff, ticker, d, min_calls, 0, 0, 0.0,
                            NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL, 0, 0, 1, 1, 1))
                continue
            (n, bull, wbull, wsum,
             n_top, bull_top, n_bot, bull_bot, scored) = rec
            unweighted = bull / n
            sig_exp = (wbull / wsum) if wsum > 0 else NEUTRAL
            top_fb = 1 if n_top == 0 else 0
            bot_fb = 1 if n_bot == 0 else 0
            sig_top = unweighted if top_fb else bull_top / n_top
            sig_bot = unweighted if bot_fb else bull_bot / n_bot
            out.append((cutoff, ticker, d, min_calls, n, scored, scored / n,
                        unweighted, sig_exp, sig_top, sig_bot,
                        n_top, n_bot, 0, top_fb, bot_fb))
    return out


def save(conn, cutoff, min_calls, rows):
    conn.execute("DELETE FROM daily_signal WHERE cutoff_date=? AND min_calls=?",
                 (cutoff, min_calls))
    conn.executemany(
        "INSERT INTO daily_signal (cutoff_date, ticker, date, min_calls, "
        "post_count, scored_count, scored_share, signal_unweighted, signal_exp, "
        "signal_top, signal_bot, n_top, n_bot, flag_empty_day, "
        "flag_top_fallback, flag_bot_fallback) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()


def run_cutoff(conn, cutoff, min_calls, write=True):
    span_end = SPAN_END[cutoff]
    n_authors, q_lo, q_hi = load_weights(conn, cutoff, min_calls)
    calendar = trading_days(conn, span_end)
    posts = aggregate_posts(conn, span_end)
    rows = build_rows(cutoff, min_calls, calendar, posts)

    empty = sum(r[13] for r in rows)
    top_fb = sum(r[14] for r in rows)
    print(f"{cutoff}  span<{span_end}  authors {n_authors:,}  "
          f"terciles {q_lo:.4f}/{q_hi:.4f}  tickers {len(calendar)}  "
          f"rows {len(rows):,}  empty {empty}  top-fallback {top_fb} "
          f"({100*top_fb/max(1,len(rows)):.2f}%)")
    if write:
        save(conn, cutoff, min_calls, rows)
    return rows


def self_test(conn, min_calls=DEFAULT_MIN_CALLS):
    """No row may be built from a post dated at or after the round's cutoff
    when that row itself sits before the cutoff, and the trust vector used
    must contain no call at or after the cutoff."""
    cutoff = "2021-07-01"
    load_weights(conn, cutoff, min_calls)
    leaked = conn.execute(
        "SELECT COUNT(*) FROM trust_scores WHERE cutoff_date=? AND min_calls=? "
        "AND grace=? AND lam_pct=? AND last_post_date >= ?",
        (cutoff, min_calls, GRACE, LAM_PCT, cutoff)).fetchone()[0]
    assert leaked == 0, f"{leaked} scored authors have a call at or after {cutoff}"

    rows = run_cutoff(conn, cutoff, min_calls, write=False)
    assert rows, "no rows produced"
    for r in rows:
        assert r[2] < SPAN_END[cutoff], f"row dated {r[2]} beyond span end"
        for v in (r[7], r[8], r[9], r[10]):
            assert 0.0 <= v <= 1.0, f"signal out of range on {r[1]} {r[2]}: {v}"
        assert r[5] <= r[4], "scored count exceeds post count"
        if r[4] == 0:
            assert r[13] == 1 and r[7] == NEUTRAL, "empty day not neutral"

    # determinism
    again = run_cutoff(conn, cutoff, min_calls, write=False)
    assert rows == again, "second run produced different output"

    # a day with posts must not silently become neutral
    live = [r for r in rows if r[4] > 0]
    assert live, "no populated days"
    print(f"self-test passed: {len(rows):,} rows, {len(live):,} populated, "
          f"no leakage, deterministic")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--as-of", help="single cutoff date")
    p.add_argument("--all-cutoffs", action="store_true")
    p.add_argument("--min-calls", type=int, default=DEFAULT_MIN_CALLS)
    p.add_argument("--dry-run", action="store_true", help="compute, do not write")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--db-path", default=str(DB_PATH))
    a = p.parse_args()

    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=MEMORY")
    init_db(conn)

    if a.self_test:
        self_test(conn, a.min_calls)
        return
    if a.all_cutoffs:
        targets = CUTOFFS
    elif a.as_of:
        if a.as_of not in SPAN_END:
            sys.exit(f"{a.as_of} is not one of the twelve cutoffs")
        targets = [a.as_of]
    else:
        sys.exit("pass --as-of, --all-cutoffs or --self-test")

    total = 0
    for c in targets:
        total += len(run_cutoff(conn, c, a.min_calls, write=not a.dry_run))
    print(f"{'computed' if a.dry_run else 'wrote'} {total:,} rows "
          f"across {len(targets)} cutoff(s) at min_calls {a.min_calls}")


if __name__ == "__main__":
    main()
