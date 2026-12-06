"""
d3_dedup_trust.py

D3: does H1 survive if repeated posts about the same stock on the same day
count once instead of many times?

The problem
-----------
53.3% of all calls repeat the same author, ticker and day. An author who posts
twenty times a day about one stock builds a track record twenty times faster
than one who posts once, without knowing anything more. And 21% of scored
authors (14,938 of 71,111) reach the 10-call minimum ONLY because of
duplicates.

H1 is the project's best trust-specific result and the one it is measured on:

    authors in the top trust tier are +1.36 percentage points more accurate on
    their NEXT quarter's calls than authors in the bottom tier, holding in 10
    of 12 quarters

If that gap is produced by heavy posters accumulating track records faster
rather than by skill, it does not mean what the thesis says it means.

What is compared
----------------
    control   every call counts, exactly as compare_formulas.py does it
    dedup     one call per author per ticker per day, in BOTH the scoring
              window and the evaluation window

Deduplicating only one of the two windows would confound the change with a
change in what is being measured, so both are done.

Where an author posted both bullish and bearish about the same stock on the
same day, the deduplicated cell carries the mean of those outcomes rather than
an arbitrary pick.

CONTROL: the control arm must reproduce the recorded +1.3633 over 12 quarters,
positive in 10 of them. Standing practice in this repository, and here it also
confirms this file computes H1 the same way `compare_formulas.py` did.

Also reported
-------------
How much the deciles actually move. If deduplication changes the numbers but
not who is in which group, that is a different story from it reshuffling the
population.

Usage:
    python d3_dedup_trust.py --self-test
    python d3_dedup_trust.py --build
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
OUT = ART / "d3_dedup_trust.csv"

CUTOFFS = ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
           "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
           "2023-01-01"]
MIN_CALLS = 10
N_DECILES = 10
RECORDED_H1 = 1.3633           # compare_formulas.py, arm raw, k=0, min_calls=10
TOL = 0.02
CHUNK = 500_000
N_BOOT = 2000
SEED = 20260911


def load(conn):
    """Streamed into arrays. message_labels is 7.2 million rows and
    compare_formulas.py reads it through a DataFrame, which is the thing the
    README warns gets killed with no traceback on a machine with under 4 GB."""
    n = conn.execute("SELECT COUNT(*) FROM message_labels").fetchone()[0]
    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM message_labels ORDER BY ticker")]
    dates = [r[0] for r in conn.execute(
        "SELECT DISTINCT post_date FROM message_labels ORDER BY post_date")]
    users = [r[0] for r in conn.execute(
        "SELECT DISTINCT user_id FROM message_labels ORDER BY user_id")]
    tk_c = {t: i for i, t in enumerate(tickers)}
    dt_c = {d: i for i, d in enumerate(dates)}
    us_c = {u: i for i, u in enumerate(users)}

    u = np.empty(n, np.int32)
    d = np.empty(n, np.int32)
    t = np.empty(n, np.int32)
    h = np.empty(n, np.int8)
    cur = conn.execute(
        "SELECT user_id, post_date, ticker, hit FROM message_labels")
    i = 0
    while True:
        rows = cur.fetchmany(CHUNK)
        if not rows:
            break
        for uid, pd_, tk, hit in rows:
            u[i] = us_c[uid]
            d[i] = dt_c[pd_]
            t[i] = tk_c[tk]
            h[i] = hit
            i += 1
    assert i == n
    return np.array(dates), u, d, t, h


def dedup(u, d, t, h, n_users, n_dates, n_tick):
    """One row per author per ticker per day, carrying the mean outcome."""
    key = (u.astype(np.int64) * n_dates + d) * n_tick + t
    uk, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    hs = np.bincount(inv, weights=h.astype(np.float64))
    uu = (uk // n_tick) // n_dates
    dd = (uk // n_tick) % n_dates
    return uu.astype(np.int32), dd.astype(np.int32), hs / cnt


def h1_gap(u, d, h, dates, n_users):
    """The H1 statistic per quarter: top decile accuracy minus bottom decile,
    in percentage points, measured on the NEXT quarter's calls."""
    out = []
    for i in range(len(CUTOFFS) - 1):
        cut, nxt = CUTOFFS[i], CUTOFFS[i + 1]
        c_i = int(np.searchsorted(dates, cut))
        n_i = int(np.searchsorted(dates, nxt))
        prior = d < c_i
        test = (d >= c_i) & (d < n_i)
        if not prior.any() or not test.any():
            continue
        pc = np.bincount(u[prior], minlength=n_users).astype(np.float64)
        ph = np.bincount(u[prior], weights=h[prior].astype(np.float64),
                         minlength=n_users)
        elig = pc >= MIN_CALLS
        if elig.sum() < 100:
            continue
        score = np.full(n_users, np.nan)
        score[elig] = ph[elig] / pc[elig]

        # deciles by rank, ties broken by order, as pd.qcut(rank(method="first"))
        idx = np.flatnonzero(elig)
        order = np.argsort(score[idx], kind="mergesort")
        dec = np.empty(len(idx), np.int64)
        dec[order] = (np.arange(len(idx)) * N_DECILES) // len(idx)
        dmap = np.full(n_users, -1, np.int64)
        dmap[idx] = dec

        tu, th = u[test], h[test].astype(np.float64)
        td = dmap[tu]
        keep = td >= 0
        if keep.sum() < 100:
            continue
        acc = np.array([th[keep & (td == k)].mean()
                        if (keep & (td == k)).sum() else np.nan
                        for k in range(N_DECILES)])
        out.append(dict(cutoff=cut, authors=int(elig.sum()),
                        calls_test=int(keep.sum()),
                        top=acc[-1], bot=acc[0],
                        gap=(acc[-1] - acc[0]) * 100,
                        dmap=dmap))
    return out


def boot(g, n_boot=N_BOOT, seed=SEED):
    g = np.asarray(g, float)
    g = g[np.isfinite(g)]
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(g, len(g), replace=True).mean()
                   for _ in range(n_boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return g.mean(), lo, hi, min(p, 1.0), int((g > 0).sum()), len(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.build:
        ap.error("pass --build or --self-test")

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    print("loading")
    dates, u, d, t, h = load(conn)
    n_users = int(u.max()) + 1
    n_dates, n_tick = len(dates), int(t.max()) + 1
    print(f"{len(u):,} calls, {n_users:,} authors")

    print("\ncontrol arm: every call counts")
    ctrl = h1_gap(u, d, h.astype(np.float64), dates, n_users)
    m, lo, hi, p, pos, nq = boot([r["gap"] for r in ctrl])
    print(f"  H1 gap {m:+.4f} pts  [{lo:+.4f}, {hi:+.4f}]  p={p:.3f}  "
          f"positive in {pos}/{nq} quarters")
    delta = abs(m - RECORDED_H1)
    print(f"  recorded {RECORDED_H1:+.4f}, delta {m - RECORDED_H1:+.4f}  "
          f"{'OK' if delta <= TOL else 'FAILED'}")
    if delta > TOL:
        sys.exit("control did not reproduce H1. Nothing below is trustworthy.")

    print("\ndeduplicating")
    du, dd, dh = dedup(u, d, t, h, n_users, n_dates, n_tick)
    print(f"  {len(u):,} calls -> {len(du):,} "
          f"({100*(1-len(du)/len(u)):.1f}% removed)")
    ded = h1_gap(du, dd, dh, dates, n_users)
    m2, lo2, hi2, p2, pos2, nq2 = boot([r["gap"] for r in ded])
    print(f"\ndedup arm: one call per author per ticker per day")
    print(f"  H1 gap {m2:+.4f} pts  [{lo2:+.4f}, {hi2:+.4f}]  p={p2:.3f}  "
          f"positive in {pos2}/{nq2} quarters")

    print(f"\n{'=' * 78}\nSIDE BY SIDE\n{'=' * 78}")
    print(f"  {'arm':<10}{'H1 gap':>10}{'95% interval':>22}{'p':>8}"
          f"{'quarters +':>12}{'authors':>10}")
    print(f"  {'control':<10}{m:>+10.4f}   [{lo:+.4f}, {hi:+.4f}]{p:>8.3f}"
          f"{pos:>8}/{nq}{np.mean([r['authors'] for r in ctrl]):>10.0f}")
    print(f"  {'dedup':<10}{m2:>+10.4f}   [{lo2:+.4f}, {hi2:+.4f}]{p2:>8.3f}"
          f"{pos2:>8}/{nq2}{np.mean([r['authors'] for r in ded]):>10.0f}")

    print(f"\n{'=' * 78}\nHOW MUCH DOES MEMBERSHIP MOVE?\n{'=' * 78}")
    rows = []
    for rc, rd in zip(ctrl, ded):
        a1, a2 = rc["dmap"], rd["dmap"]
        both = (a1 >= 0) & (a2 >= 0)
        if not both.any():
            continue
        top_c = set(np.flatnonzero(both & (a1 == N_DECILES - 1)))
        top_d = set(np.flatnonzero(both & (a2 == N_DECILES - 1)))
        bot_c = set(np.flatnonzero(both & (a1 == 0)))
        bot_d = set(np.flatnonzero(both & (a2 == 0)))
        rows.append(dict(
            cutoff=rc["cutoff"],
            scored_control=int((a1 >= 0).sum()),
            scored_dedup=int((a2 >= 0).sum()),
            same_decile=float((a1[both] == a2[both]).mean()),
            top_overlap=len(top_c & top_d) / max(len(top_c | top_d), 1),
            bot_overlap=len(bot_c & bot_d) / max(len(bot_c | bot_d), 1),
            gap_control=rc["gap"], gap_dedup=rd["gap"]))
    r = pd.DataFrame(rows)
    print(f"  scored authors: control {r.scored_control.mean():,.0f}, "
          f"dedup {r.scored_dedup.mean():,.0f} "
          f"({100*(r.scored_dedup.mean()/r.scored_control.mean()-1):+.1f}%)")
    print(f"  authors landing in the SAME decile: {r.same_decile.mean():.1%}")
    print(f"  top decile overlap (Jaccard):    {r.top_overlap.mean():.1%}")
    print(f"  bottom decile overlap (Jaccard): {r.bot_overlap.mean():.1%}")

    ART.mkdir(exist_ok=True)
    r.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


def self_test():
    """Two planted authors and a known answer.

    SPAMMER posts 30 times about one stock on one day, and is right. With
    duplicates counted that is a 30-call perfect record, which sails past the
    10-call minimum and lands in the top decile. Deduplicated it is ONE call
    and the author drops out of scoring entirely.

    STEADY posts once a day on 30 different days at a 70% hit rate. Neither
    weighting should change that author at all.
    """
    n_dates, n_tick = 400, 5
    u, d, t, h = [], [], [], []
    for k in range(30):                      # SPAMMER: user 0
        u.append(0); d.append(10); t.append(0); h.append(1)
    for k in range(30):                      # STEADY: user 1
        u.append(1); d.append(10 + k); t.append(k % n_tick)
        h.append(1 if k % 10 < 7 else 0)
    u = np.array(u, np.int32); d = np.array(d, np.int32)
    t = np.array(t, np.int32); h = np.array(h, np.int8)

    print(f"   before dedup: {len(u)} calls")
    pc = np.bincount(u, minlength=2)
    print(f"     SPAMMER {pc[0]} calls (all one stock, one day), "
          f"hit rate {h[u==0].mean():.2f}")
    print(f"     STEADY  {pc[1]} calls over 30 days, "
          f"hit rate {h[u==1].mean():.2f}")

    du, dd, dh = dedup(u, d, t, h, 2, n_dates, n_tick)
    pc2 = np.bincount(du, minlength=2)
    print(f"\n   after dedup: {len(du)} calls")
    print(f"     SPAMMER {pc2[0]} call")
    print(f"     STEADY  {pc2[1]} calls")

    assert pc[0] == 30 and pc2[0] == 1, \
        "the spammer's 30 same-day same-ticker posts did not collapse to one"
    assert pc[1] == 30 and pc2[1] == 30, \
        "the steady author was changed by deduplication and must not be"
    assert pc[0] >= MIN_CALLS > pc2[0], \
        "the spammer should qualify for scoring before dedup and not after"
    assert abs(dh[du == 1].mean() - h[u == 1].mean()) < 1e-9, \
        "the steady author's hit rate changed"
    print(f"\n   PASS: the spammer qualifies for scoring on duplicates alone")
    print(f"   ({pc[0]} calls, above the {MIN_CALLS} minimum) and drops out")
    print(f"   entirely once deduplicated. The steady author is untouched.")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
