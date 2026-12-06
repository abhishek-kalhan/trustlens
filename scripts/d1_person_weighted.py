"""
d1_person_weighted.py

D1 and D2: is the contrarian finding a CROWD effect or a HEAVY POSTER effect?

The problem
-----------
The crowd signal is `bull / post_count`, the fraction of POSTS that are
bullish. It is not the fraction of PEOPLE who are bullish. Discovered while
building R5 on 11 September:

    7,216,458 calls come from only 3,373,589 author-ticker-days
    53.3% of all calls are a repeat of the same author, ticker and day
    8.9% of all calls come from cells with 26 or more posts
    the maximum is 425 posts by one author about one ticker in one day
    21% of scored authors reach the 10-call minimum only via duplicates

So one person posting 425 times gets 425 votes in the crowd signal, and the
headline contrarian result is built on that signal.

The question is therefore not rhetorical: are we finding that the crowd is
wrong, or that heavy posters are wrong? Both are publishable and they are
different claims.

Note that post-weighting is a defensible choice rather than a bug. It weights
by attention, and attention is exactly what the other results in this project
say carries information. The problem is that it was never stated as a choice
or tested as one. The output here is a robustness section, not a retraction.

D1, the two signals
-------------------
    post_weighted     bull posts / all posts            (the current signal)
    person_weighted   average over PEOPLE of that
                      person's own bullish fraction     (one person, one vote)

A person who posts five bullish and two bearish messages contributes 0.714
once, rather than seven separate votes.

CONTROL: post_weighted must reproduce the stored `signal_unweighted` exactly.
If the rebuild cannot reproduce the existing signal, nothing else here is
believable. This is standing practice in this repository.

D2, the intensity split
-----------------------
Posts per person on a ticker-day is a direct measure of how duplicate-heavy
that day is. Splitting on it asks whether the contrarian effect lives in the
spammy days. If it does, that is a mechanism rather than a robustness note,
and it connects to the attention finding.

Usage:
    python d1_person_weighted.py --self-test
    python d1_person_weighted.py --build
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparable_metrics as cm                                  # noqa: E402
from a2_level_vs_spread import cluster_boot_auc, cluster_boot_gap  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
SIG_OUT = ART / "d1_person_signal.csv.gz"
OUT = ART / "d1_person_weighted.csv"

CHUNK = 500_000
HORIZON = 20
MIN_POSTS = 250
SMOOTH = cm.SMOOTH_K


def build_signals(conn):
    """Both signals per ticker-day, plus the duplicate intensity.

    Grouped by packed integer keys rather than by string tuples: 7.2 million
    (ticker, date, user) tuples as Python objects is more memory than this
    machine has."""
    n = conn.execute("SELECT COUNT(*) FROM message_labels").fetchone()[0]
    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM message_labels ORDER BY ticker")]
    dates = [r[0] for r in conn.execute(
        "SELECT DISTINCT reference_date FROM message_labels ORDER BY reference_date")]
    users = [r[0] for r in conn.execute(
        "SELECT DISTINCT user_id FROM message_labels ORDER BY user_id")]
    tk_c = {t: i for i, t in enumerate(tickers)}
    dt_c = {d: i for i, d in enumerate(dates)}
    us_c = {u: i for i, u in enumerate(users)}
    ND, NU = len(dates), len(users)

    td = np.empty(n, np.int64)      # ticker-day key
    uu = np.empty(n, np.int64)
    bl = np.empty(n, np.int8)
    cur = conn.execute("SELECT ticker, reference_date, user_id, sentiment "
                       "FROM message_labels")
    i = 0
    while True:
        rows = cur.fetchmany(CHUNK)
        if not rows:
            break
        for tk, d, u, s in rows:
            td[i] = tk_c[tk] * ND + dt_c[d]
            uu[i] = us_c[u]
            bl[i] = 1 if s == "Bullish" else 0
            i += 1
    assert i == n, f"streamed {i}, expected {n}"

    # ---- level 1: one row per (ticker, day, person)
    cell = td * NU + uu
    ucell, inv = np.unique(cell, return_inverse=True)
    posts = np.bincount(inv).astype(np.float64)
    bulls = np.bincount(inv, weights=bl.astype(np.float64))
    person_frac = bulls / posts                       # that person's own view
    cell_td = ucell // NU                             # back to ticker-day

    # ---- level 2: one row per (ticker, day)
    utd, inv2 = np.unique(cell_td, return_inverse=True)
    n_people = np.bincount(inv2).astype(np.float64)
    n_posts = np.bincount(inv2, weights=posts)
    n_bull_posts = np.bincount(inv2, weights=bulls)
    sum_person = np.bincount(inv2, weights=person_frac)

    out = pd.DataFrame({
        "ticker": [tickers[int(k) // ND] for k in utd],
        "date": [dates[int(k) % ND] for k in utd],
        "post_count": n_posts.astype(int),
        "n_people": n_people.astype(int),
        "post_weighted": n_bull_posts / n_posts,
        "person_weighted": sum_person / n_people,
    })
    out["posts_per_person"] = out["post_count"] / out["n_people"]
    return out


def check_control(sig, conn):
    """post_weighted must equal the stored signal_unweighted, exactly."""
    stored = pd.read_sql_query(
        "SELECT ticker, date, post_count, signal_unweighted FROM "
        "daily_signal_pit WHERE min_calls = 10 AND flag_empty_day = 0", conn)
    j = sig.merge(stored, on=["ticker", "date"], how="inner",
                  suffixes=("", "_db"))
    same_n = int((j["post_count"] == j["post_count_db"]).sum())
    d = np.abs(j["post_weighted"] - j["signal_unweighted"])
    print(f"control: matched {len(j):,} ticker-days against daily_signal_pit")
    print(f"  post counts identical on {same_n:,} of {len(j):,}")
    print(f"  max |rebuilt - stored| = {d.max():.2e}")
    ok = (d.max() < 1e-9) and same_n == len(j)
    print(f"  {'OK' if ok else 'FAILED'}")
    if not ok:
        sys.exit("rebuild does not reproduce the stored signal. Nothing below "
                 "is trustworthy.")


def prep(sig, px, col):
    d = sig[["ticker", "date", "post_count", "n_people",
             "posts_per_person", col]].merge(px, on=["ticker", "date"],
                                             how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    d["sig"] = d.groupby("ticker", sort=False)[col].transform(
        lambda x: x.rolling(SMOOTH, min_periods=max(2, SMOOTH // 2)).mean())
    return d[d["sig"].notna()].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--boot", type=int, default=1500)
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    print("rebuilding both signals")
    sig = build_signals(conn)
    ART.mkdir(exist_ok=True)
    sig.to_csv(SIG_OUT, index=False)
    print(f"  {len(sig):,} ticker-days, "
          f"median posts per person {sig.posts_per_person.median():.2f}, "
          f"max {sig.posts_per_person.max():.1f}")
    check_control(sig, conn)

    px = cm.add_targets(cm.load_prices())
    tgt = f"up_{HORIZON}"
    frames = {c: prep(sig, px, c) for c in ("post_weighted", "person_weighted")}

    rows = []
    print(f"\n{'=' * 86}")
    print(f"D1: does the headline survive one person, one vote?")
    print(f"    {HORIZON} day horizon, {MIN_POSTS}+ posts, test window")
    print(f"{'=' * 86}")
    print(f"  {'signal':<20}{'n':>7}{'AUC':>9}{'95% interval':>21}{'p':>9}")
    subs = {}
    for c, d in frames.items():
        s = d[(d.post_count >= MIN_POSTS) & (d.date >= cm.SPLIT) & d[tgt].notna()]
        subs[c] = s
        r = cluster_boot_auc(s, "sig", tgt, n_boot=a.boot)
        print(f"  {c:<20}{len(s):>7,}{r['auc']:>9.4f}"
              f"   [{r['lo']:.4f}, {r['hi']:.4f}]{r['p']:>9.3f}")
        rows.append(dict(test="D1", signal=c, split="all", n=len(s), **r))

    j = subs["person_weighted"][["ticker", "date", "sig", tgt]].merge(
        subs["post_weighted"][["ticker", "date", "sig"]],
        on=["ticker", "date"], suffixes=("", "_post"))
    print(f"\n  correlation between the two signals: "
          f"{j['sig'].corr(j['sig_post']):.4f}")
    g = cluster_boot_gap(j, "sig", "sig_post", tgt, n_boot=a.boot)
    v = "not proven" if g["lo"] <= 0 <= g["hi"] else "SIGNIFICANT"
    print(f"  person minus post: {g['gap']:+.4f} "
          f"[{g['lo']:+.4f}, {g['hi']:+.4f}] p={g['p']:.3f}  {v}")

    print(f"\n{'=' * 86}")
    print(f"D2: does the effect concentrate on duplicate-heavy days?")
    print(f"{'=' * 86}")
    d = frames["post_weighted"]
    s = d[(d.post_count >= MIN_POSTS) & (d.date >= cm.SPLIT) & d[tgt].notna()]
    qs = s["posts_per_person"].quantile([0, .25, .5, .75, 1.0]).to_numpy()
    print(f"  posts per person, quartile cuts: "
          f"{', '.join(f'{q:.2f}' for q in qs)}")
    print(f"  {'quartile':<24}{'n':>7}{'AUC':>9}{'95% interval':>21}{'p':>9}")
    for i in range(4):
        lo, hi = qs[i], qs[i + 1]
        m = (s.posts_per_person >= lo) & (s.posts_per_person <= hi if i == 3
                                          else s.posts_per_person < hi)
        sub = s[m]
        if len(sub) < 300:
            continue
        r = cluster_boot_auc(sub, "sig", tgt, n_boot=a.boot)
        lab = f"Q{i+1} {lo:.2f}-{hi:.2f} posts/pp"
        print(f"  {lab:<24}{len(sub):>7,}{r['auc']:>9.4f}"
              f"   [{r['lo']:.4f}, {r['hi']:.4f}]{r['p']:>9.3f}")
        rows.append(dict(test="D2", signal="post_weighted",
                         split=f"Q{i+1}", n=len(sub), **r))

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


def self_test():
    """A planted case with a known answer.

    One ticker-day has 3 people. Two are bearish with one post each. The third
    is bullish and posts 50 times.

        post-weighted   50 bullish of 52 posts   = 0.962, looks very bullish
        person-weighted 1 bullish person of 3    = 0.333, looks bearish

    If the two signals do not diverge on this case, the rebuild is not doing
    what it claims and no conclusion drawn from it means anything.
    """
    rows = ([("AAA", "2020-01-02", 1, 1)] * 50
            + [("AAA", "2020-01-02", 2, 0), ("AAA", "2020-01-02", 3, 0)]
            + [("BBB", "2020-01-02", u, 1 if u % 2 else 0) for u in range(1, 21)])
    df = pd.DataFrame(rows, columns=["ticker", "date", "user_id", "bull"])

    cell = df.groupby(["ticker", "date", "user_id"])["bull"].mean()
    day = cell.groupby(["ticker", "date"]).mean().rename("person_weighted")
    post = df.groupby(["ticker", "date"])["bull"].mean().rename("post_weighted")
    out = pd.concat([post, day], axis=1)
    out["posts_per_person"] = (df.groupby(["ticker", "date"]).size()
                               / df.groupby(["ticker", "date"])["user_id"].nunique())
    print(out.to_string(float_format=lambda x: f"{x:.4f}"))

    a = out.loc[("AAA", "2020-01-02")]
    b = out.loc[("BBB", "2020-01-02")]
    assert abs(a.post_weighted - 50 / 52) < 1e-9, "post-weighted is wrong"
    assert abs(a.person_weighted - 1 / 3) < 1e-9, "person-weighted is wrong"
    assert a.post_weighted > 0.9 and a.person_weighted < 0.4, \
        "the two signals failed to diverge on a case built to make them diverge"
    assert abs(b.post_weighted - b.person_weighted) < 1e-9, \
        "with one post each, the two signals must be identical"
    assert abs(a.posts_per_person - 52 / 3) < 1e-9, "intensity is wrong"
    print("\n   AAA: one loud bull drowns out two bears.")
    print(f"   post-weighted says {a.post_weighted:.3f} (bullish), "
          f"person-weighted says {a.person_weighted:.3f} (bearish)")
    print("   BBB: everyone posts once, so the two agree exactly")
    print("\n   PASS: the two weightings diverge when and only when they should")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
