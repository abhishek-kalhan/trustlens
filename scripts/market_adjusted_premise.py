#!/usr/bin/env python3
"""Test the premise behind market-adjusted outcomes, before building it.

The premise
-----------
A call is currently correct if the stock went up. 73.4% of all calls are
bullish, the median scored author is 91.1% bullish, and 2018 to 2022 was mostly
a rising market. So the worry is that a permanent optimist collects free credit
for the market going up, and the trust score is partly measuring how bullish
someone is rather than whether they were right.

The proposed fix is to count a bullish call correct only if the stock beat the
market that day, where market is an equal-weight index of our own 38 tickers.

Why this script exists instead of the fix
-----------------------------------------
Building the fix means recomputing trust over 7.2 million rows, re-aggregating
the daily signal, rebuilding the model feature table, and re-running everything
that touches trust. That is half a day of work plus memory risk, close to a
freeze date. The project's own pattern is to measure a premise first: the flat
class was proposed, its premise was tested, the premise failed, and it was
correctly never built.

Two pieces of existing evidence already point against this premise:

  - The Peirce skill score (T2.1) scores exactly zero for any strategy that
    ignores the outcome, including always saying bullish. It is the same
    correction reached from a different direction. Out of sample it scored
    0.5093 against the raw hit rate's 0.5227, so slightly WORSE.
  - corr(an author's bullish share, their hit rate) = -0.048, recorded as a
    retraction of the claim that trust measures bullishness.

But T2.1 is not a clean answer, because it also required authors who call both
ways, which cut the scored share of posts from 75% to 41%. It may have failed on
coverage rather than on the correction. Market adjustment has no coverage cost:
every author keeps every call, only the definition of correct changes. So the
question is genuinely open and worth one cheap measurement.

What this measures
------------------
Not "do the scores change". They will change. The question is whether the
adjusted scores are BETTER, and better means what H1 means: do they separate
authors by their FUTURE accuracy more sharply than raw scores do.

So it is H1 in miniature, at a single cutoff, with no pipeline rebuild:

  1. Score every author on calls that resolved BEFORE the cutoff, both ways.
  2. Measure every author's accuracy on calls that resolved AFTER it, both ways.
  3. Compare the top-tercile minus bottom-tercile gap in future accuracy.

Step 3 is the number that decides it. If adjusted scoring picks authors who go
on to be more accurate than the ones raw scoring picks, it is worth building. If
the gap is the same or smaller, the premise has been tested and answered, and
that is a paragraph in the thesis instead of a day of work.

Read only. Opens the database, writes nothing to it.

Usage
-----
    python scripts/market_adjusted_premise.py --self-test
    python scripts/market_adjusted_premise.py
    python scripts/market_adjusted_premise.py --cutoff 2021-01-01
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
OUT = REPO_ROOT / "artifacts" / "market_adjusted_premise.csv"

CUTOFF = "2020-01-01"      # the first registered walk-forward cutoff
MIN_CALLS = 10             # the registered minimum
CHUNK = 400_000            # rows per read, so a 4 GB machine survives


def market_return_by_day(conn):
    """Equal-weight index return for each reference date.

    Built from message_labels rather than the price table on purpose: the label
    rows already carry reference_close and target_close, so the index is
    measured over exactly the same window as the call it will be compared
    against. Taking it from the price table would risk an off-by-one between
    "the day the call was measured over" and "the day the index was measured
    over", and at a one day horizon that error would be the whole signal.

    One row per ticker per reference date, so this is about 47,000 rows, not
    7.2 million.
    """
    px = pd.read_sql_query(
        "SELECT DISTINCT ticker, reference_date, reference_close, target_close "
        "FROM message_labels", conn)
    px["ret"] = px["target_close"] / px["reference_close"] - 1.0
    idx = px.groupby("reference_date").agg(
        mkt=("ret", "mean"), n_tickers=("ret", "size")).reset_index()
    return idx, px


def adjusted_hit(said_up, ret, mkt):
    """A bullish call is correct only if the stock BEAT the index.

    Strictly greater, so a stock that exactly matches the index counts as not
    beating it. That matches the tie convention everywhere else in this project,
    where a flat day counts as down.
    """
    beat = ret > mkt
    return (said_up == beat).astype(np.int8)


def accumulate(conn, idx, chunk=CHUNK):
    """One pass over message_labels, totals per author, in chunks.

    message_labels is 7.2 million rows and pulling it through a DataFrame in one
    go is what gets scripts killed on this machine with no traceback. Each chunk
    is reduced to one row per author before the next is read, so peak memory is
    the chunk plus about 300,000 author rows.
    """
    mkt = dict(zip(idx["reference_date"], idx["mkt"]))
    parts = []
    seen = 0
    q = ("SELECT user_id, ticker, reference_date, reference_close, "
         "target_close, target_date, sentiment, hit FROM message_labels")
    for df in pd.read_sql_query(q, conn, chunksize=chunk):
        seen += len(df)
        df["ret"] = df["target_close"] / df["reference_close"] - 1.0
        df["mkt"] = df["reference_date"].map(mkt)
        df = df.dropna(subset=["mkt"])
        said_up = (df["sentiment"].str.lower().str.startswith("bull")).to_numpy()
        df["hit_adj"] = adjusted_hit(said_up, df["ret"].to_numpy(),
                                     df["mkt"].to_numpy())
        df["said_up"] = said_up.astype(np.int8)
        df["past"] = (df["target_date"] < CUTOFF_HOLDER[0]).astype(np.int8)
        g = df.groupby(["user_id", "past"]).agg(
            n=("hit", "size"), hits_raw=("hit", "sum"),
            hits_adj=("hit_adj", "sum"), bull=("said_up", "sum")).reset_index()
        parts.append(g)
        print(f"  {seen:,} rows read", end="\r", flush=True)
    print(f"  {seen:,} rows read, done          ")
    allg = pd.concat(parts, ignore_index=True)
    return allg.groupby(["user_id", "past"], as_index=False).sum()


def to_wide(totals):
    """One row per author: past and future counts side by side."""
    past = totals[totals["past"] == 1].drop(columns="past")
    fut = totals[totals["past"] == 0].drop(columns="past")
    w = past.merge(fut, on="user_id", suffixes=("_past", "_fut"))
    w["raw_score"] = w["hits_raw_past"] / w["n_past"]
    w["adj_score"] = w["hits_adj_past"] / w["n_past"]
    w["bull_share"] = w["bull_past"] / w["n_past"]
    w["raw_future"] = w["hits_raw_fut"] / w["n_fut"]
    w["adj_future"] = w["hits_adj_fut"] / w["n_fut"]
    return w


def tercile_gap(score, outcome, weights=None):
    """Top third minus bottom third, on the OUTCOME, split by the SCORE.

    Weighted by each author's number of future calls, so an author with 400
    later calls counts more than one with 10. An unweighted mean of per-author
    rates would let the noisiest authors dominate.
    """
    lo, hi = np.quantile(score, [1 / 3, 2 / 3])
    top, bot = score >= hi, score <= lo
    w = np.ones_like(outcome) if weights is None else weights
    if not top.any() or not bot.any():
        return np.nan, 0, 0
    t = np.average(outcome[top], weights=w[top])
    b = np.average(outcome[bot], weights=w[bot])
    return t - b, int(top.sum()), int(bot.sum())


def spearman(a, b):
    """Rank correlation, no scipy."""
    ra = np.asarray(pd.Series(np.asarray(a)).rank(), dtype=float)
    rb = np.asarray(pd.Series(np.asarray(b)).rank(), dtype=float)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def compare(w, label=""):
    """The whole comparison, printed and returned as rows."""
    rows = []
    w = w[w["n_past"] >= MIN_CALLS].copy()
    if w.empty:
        sys.exit(f"no authors with {MIN_CALLS} or more calls before the cutoff")
    wt = w["n_fut"].to_numpy(float)

    print(f"\n{'=' * 76}")
    print(f"AUTHORS SCORED{label}")
    print("=" * 76)
    print(f"  {len(w):,} authors with {MIN_CALLS}+ calls resolved before the cutoff")
    print(f"  {w['n_past'].sum():,} past calls, {w['n_fut'].sum():,} future calls")
    print(f"  base rate before cutoff:  raw {w['hits_raw_past'].sum()/w['n_past'].sum():.4f}"
          f"   adjusted {w['hits_adj_past'].sum()/w['n_past'].sum():.4f}")
    print(f"  base rate after  cutoff:  raw {w['hits_raw_fut'].sum()/w['n_fut'].sum():.4f}"
          f"   adjusted {w['hits_adj_fut'].sum()/w['n_fut'].sum():.4f}")

    print(f"\n{'=' * 76}")
    print("DO THE SCORES EVEN MOVE?")
    print("=" * 76)
    rho = spearman(w["raw_score"], w["adj_score"])
    dec_raw = pd.qcut(w["raw_score"].rank(method="first"), 10, labels=False)
    dec_adj = pd.qcut(w["adj_score"].rank(method="first"), 10, labels=False)
    same = float((dec_raw == dec_adj).mean())
    top_raw = set(w["user_id"][dec_raw == 9])
    top_adj = set(w["user_id"][dec_adj == 9])
    overlap = len(top_raw & top_adj) / max(1, len(top_raw))
    print(f"  rank correlation between raw and adjusted scores: {rho:.4f}")
    print(f"  authors staying in the same decile:               {100*same:.1f}%")
    print(f"  top decile membership retained:                   {100*overlap:.1f}%")
    rows += [dict(metric="rank_correlation", value=rho),
             dict(metric="same_decile_share", value=same),
             dict(metric="top_decile_overlap", value=overlap)]

    print(f"\n{'=' * 76}")
    print("IS THE PREMISE TRUE? does raw scoring reward being bullish?")
    print("=" * 76)
    c_raw = spearman(w["bull_share"], w["raw_score"])
    c_adj = spearman(w["bull_share"], w["adj_score"])
    print(f"  corr(bullish share, raw score)      {c_raw:+.4f}")
    print(f"  corr(bullish share, adjusted score) {c_adj:+.4f}")
    print(f"\n  The premise says the first should be clearly positive, because a")
    print(f"  permabull would be collecting free credit. If it is near zero the")
    print(f"  premise is not describing this data.")
    rows += [dict(metric="corr_bullshare_raw", value=c_raw),
             dict(metric="corr_bullshare_adj", value=c_adj)]

    print(f"\n{'=' * 76}")
    print("THE ONE THAT DECIDES IT: which scoring picks authors who go on")
    print("to be more accurate? (top third minus bottom third, future calls)")
    print("=" * 76)
    print(f"\n{'scored by':<22}{'judged on':<22}{'gap':>10}{'top n':>9}{'bot n':>9}")
    results = {}
    for sname, score in (("raw hit rate", w["raw_score"].to_numpy()),
                         ("market adjusted", w["adj_score"].to_numpy())):
        for oname, out in (("raw future acc", w["raw_future"].to_numpy()),
                           ("adjusted future acc", w["adj_future"].to_numpy())):
            gap, nt, nb = tercile_gap(score, out, wt)
            results[(sname, oname)] = gap
            print(f"{sname:<22}{oname:<22}{gap:>+10.4f}{nt:>9,}{nb:>9,}")
            rows.append(dict(metric=f"gap[{sname}|{oname}]", value=gap))

    print()
    same_metric = [("raw hit rate", "raw future acc"),
                   ("market adjusted", "adjusted future acc")]
    a = results[same_metric[0]]
    b = results[same_metric[1]]
    print(f"  Each scoring judged on its OWN definition of correct:")
    print(f"    raw scoring, raw outcome           {a:+.4f}")
    print(f"    adjusted scoring, adjusted outcome {b:+.4f}")
    print(f"    difference                         {b - a:+.4f}")
    rows.append(dict(metric="gap_difference_like_for_like", value=b - a))

    print()
    if b > a + 0.002:
        print("  ==> Market adjustment separates authors MORE sharply.")
        print("      The premise holds and building it is justified.")
        verdict = "supported"
    elif b < a - 0.002:
        print("  ==> Market adjustment separates authors LESS sharply.")
        print("      The premise fails. Do not build it. Report this instead.")
        verdict = "fails"
    else:
        print("  ==> The two are within 0.002 of each other, which is nothing.")
        print("      The premise is not supported and not worth half a day.")
        verdict = "no difference"
    rows.append(dict(metric="verdict", value=verdict))
    return rows, verdict


CUTOFF_HOLDER = [CUTOFF]


def run(conn):
    print(f"cutoff {CUTOFF_HOLDER[0]}, min_calls {MIN_CALLS}")
    print("\nbuilding the equal-weight index from the label windows")
    idx, px = market_return_by_day(conn)
    print(f"  {len(idx):,} reference dates, "
          f"{idx['n_tickers'].mean():.1f} tickers per day on average "
          f"(min {idx['n_tickers'].min()})")
    print(f"  index return: mean {idx['mkt'].mean()*100:+.4f}% per day, "
          f"share of up days {float((idx['mkt']>0).mean()):.3f}")

    print("\nreading message_labels in chunks")
    totals = accumulate(conn, idx)
    w = to_wide(totals)
    rows, verdict = compare(w)

    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\n{len(rows)} rows written to {OUT.relative_to(REPO_ROOT)}")


def self_test():
    """Plant two worlds where the right answer is known by construction."""
    print("self-test\n")
    rng = np.random.default_rng(4)

    def world(n_authors, n_calls, skill, bull_bias,
              mkt_mean=0.0010, mkt_sd=0.015, stock_sd=0.020):
        """Build author level past and future counts from a real return model.

        Each call draws an index return m and the stock's excess return e over
        the index. The stock's own return is m + e. So:

            beat the index  =  e > 0        <- what skill controls
            the stock rose  =  m + e > 0    <- what the raw hit rate measures

        With mkt_mean positive the index rises more often than not, so a
        permabull is right more often than chance under the RAW definition
        while having no skill at all. That is exactly the premise, planted.

        An earlier version of this function had a bug worth recording: it
        wrote `rng.random(n) < drift * 250` with drift 0.004, which is
        `< 1.0`, so every stock rose on every call and the raw hit rate became
        the bullish share exactly. The correlation came out at +1.0000, which
        is what gave it away. A planted world that is too kind produces a test
        that cannot fail.
        """
        recs = []
        for a in range(n_authors):
            p_bull, sk = bull_bias[a], skill[a]
            for period in ("past", "fut"):
                n = n_calls
                said_up = rng.random(n) < p_bull
                # skill is the edge in picking stocks that beat the index
                p_beat = np.where(said_up, 0.5 + sk, 0.5 - sk)
                beat = rng.random(n) < p_beat
                e = np.abs(rng.normal(0, stock_sd, n)) * np.where(beat, 1, -1)
                m = rng.normal(mkt_mean, mkt_sd, n)
                went_up = (m + e) > 0
                recs.append(dict(user_id=a, period=period, n=n,
                                 hits_raw=int((said_up == went_up).sum()),
                                 hits_adj=int((said_up == beat).sum()),
                                 bull=int(said_up.sum())))
        d = pd.DataFrame(recs)
        past = d[d.period == "past"].drop(columns="period")
        fut = d[d.period == "fut"].drop(columns="period")
        w = past.merge(fut, on="user_id", suffixes=("_past", "_fut"))
        w["raw_score"] = w["hits_raw_past"] / w["n_past"]
        w["adj_score"] = w["hits_adj_past"] / w["n_past"]
        w["bull_share"] = w["bull_past"] / w["n_past"]
        w["raw_future"] = w["hits_raw_fut"] / w["n_fut"]
        w["adj_future"] = w["hits_adj_fut"] / w["n_fut"]
        return w

    N, C = 900, 120

    # World A: NOBODY has skill. Authors differ only in how bullish they are,
    # and the market drifts up. This is the premise's own story. Raw scoring
    # should reward bullishness; adjusted scoring should not.
    print("  World A: no skill at all, authors differ only in bullishness,")
    print("           and the market drifts up. The premise's own story,")
    print("           planted DELIBERATELY STRONG. The point of a self test is")
    print("           to prove the detector fires when the effect is large.")
    print("           How large it is in the real data is what the real run")
    print("           is for, and it will be far smaller than this.")
    bull = rng.uniform(0.1, 0.98, N)
    wa = world(N, C, np.zeros(N), bull, mkt_mean=0.008, mkt_sd=0.012)

    # State the planted effect size rather than leaving it inside a parameter.
    # A permabull and a permabear in this world have no skill whatever, so any
    # gap between their raw hit rates is the free credit the premise describes.
    probe = world(2, 4000, np.zeros(2), np.array([1.0, 0.0]),
                  mkt_mean=0.008, mkt_sd=0.012)
    pb = probe["raw_score"].to_numpy()
    print(f"    planted world: a permabull scores {pb[0]:.3f} raw and a "
          f"permabear {pb[1]:.3f},")
    print(f"    a free gap of {pb[0]-pb[1]:+.3f} with zero skill on either side")
    assert pb[0] - pb[1] > 0.20, (
        f"the planted world was supposed to hand permabulls a large free "
        f"advantage and only gave them {pb[0]-pb[1]:+.3f}, so World A does not "
        f"contain the premise it claims to test")
    ca_raw = spearman(wa["bull_share"], wa["raw_score"])
    ca_adj = spearman(wa["bull_share"], wa["adj_score"])
    print(f"    corr(bullish share, raw score)      {ca_raw:+.4f}")
    print(f"    corr(bullish share, adjusted score) {ca_adj:+.4f}")
    assert ca_raw > 0.50, (
        f"planted a world where bullishness IS rewarded and the raw "
        f"correlation only reached {ca_raw:+.4f}, so this test cannot detect "
        f"the premise even when it is true")
    assert abs(ca_adj) < abs(ca_raw) / 3, (
        f"market adjustment was supposed to remove the bullishness reward, "
        f"raw {ca_raw:+.4f} adjusted {ca_adj:+.4f}")
    print(f"    the check CAN see the premise when the premise is true")

    # and in that world, adjusted scoring must separate future accuracy better,
    # because raw scoring is ranking authors by bullishness rather than skill
    wt = wa["n_fut"].to_numpy(float)
    g_raw, _, _ = tercile_gap(wa["raw_score"].to_numpy(),
                              wa["raw_future"].to_numpy(), wt)
    g_adj, _, _ = tercile_gap(wa["adj_score"].to_numpy(),
                              wa["adj_future"].to_numpy(), wt)
    print(f"    future gap, raw scoring on raw outcome:      {g_raw:+.4f}")
    print(f"    future gap, adjusted scoring on adjusted:    {g_adj:+.4f}")
    assert g_adj < g_raw, (
        "in a world with zero real skill, raw scoring should show a LARGER "
        "apparent gap than adjusted scoring, because it is ranking on "
        "bullishness which persists. It did not.")
    print(f"    with no real skill, raw scoring shows the bigger fake gap")

    # World B: real skill, no bullishness differences. Both should separate,
    # and neither should look like a bullishness effect.
    print("\n  World B: real skill, everyone equally bullish.")
    skill = rng.uniform(-0.10, 0.10, N)
    wb = world(N, C, skill, np.full(N, 0.6), mkt_mean=0.008, mkt_sd=0.012)
    wt = wb["n_fut"].to_numpy(float)
    gb_raw, _, _ = tercile_gap(wb["raw_score"].to_numpy(),
                               wb["raw_future"].to_numpy(), wt)
    gb_adj, _, _ = tercile_gap(wb["adj_score"].to_numpy(),
                               wb["adj_future"].to_numpy(), wt)
    cb = spearman(wb["bull_share"], wb["raw_score"])
    print(f"    future gap, raw:      {gb_raw:+.4f}")
    print(f"    future gap, adjusted: {gb_adj:+.4f}")
    print(f"    corr(bullish share, raw score): {cb:+.4f}")
    assert gb_adj > 0.02, "real skill should show up under adjusted scoring"
    assert abs(cb) < 0.30, (
        f"with bullishness held constant the correlation should be near zero, "
        f"got {cb:+.4f}")
    print(f"    real skill shows up, and is not mistaken for bullishness")

    # the tie convention
    said = np.array([True, False])
    h = adjusted_hit(said, np.array([0.01, 0.01]), np.array([0.01, 0.01]))
    assert h[0] == 0 and h[1] == 1, (
        "a stock exactly matching the index must count as NOT beating it, so "
        "a bullish call on it is wrong and a bearish call is right")
    print(f"\n  tie convention: matching the index exactly counts as not beating it")

    print("\nself-test passed")


def main():
    # declared first because argparse reads MIN_CALLS for its default, and
    # Python requires the global statement before any use in the function
    global MIN_CALLS
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cutoff", default=CUTOFF,
                   help="score on calls resolving before this, measure after")
    p.add_argument("--min-calls", type=int, default=MIN_CALLS)
    p.add_argument("--db-path", default=str(DB_PATH))
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()

    if a.self_test:
        self_test()
        return

    MIN_CALLS = a.min_calls
    CUTOFF_HOLDER[0] = a.cutoff

    path = Path(a.db_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    conn = sqlite3.connect(str(path))
    try:
        run(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
