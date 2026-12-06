"""
r3_bouadjenek.py

R3: replicate Bouadjenek, Sanner and Wu (2022, ACM TWEB), "A User-Centric
Analysis of Social Media for Stock Market Prediction".

Why this one is the useful control on the whole project
--------------------------------------------------------
They do NOT weight users. They REMOVE the worst ones and then treat everybody
else equally. 330,000 users, no small-sample correction of any kind, and they
report only about four accuracy points of benefit from user filtering.

That is the precedent that protects this thesis. If a study an order of
magnitude larger than ours gets four points from filtering users, our null is a
property of this kind of data rather than a flaw in our method.

Their method
------------
Identify the most consistently wrong users by pointwise mutual information
between a user's self-labelled sentiment and what the market actually did, then
remove the worst 200. Their volume rule is that a cashtag must appear in more
than 500 posts in a 7 day window.

Metrics: accuracy and Precision@5, @10, @50, across horizons from 4 to 149
business days.

How PMI is computed here
------------------------
For each author, the association between their calls and the outcomes:

    PMI = log( observed hit rate / hit rate expected under independence )

Expected-under-independence uses that author's OWN bullish share against the
market's up rate, not a flat 50%. That matters here: 73.4% of all calls are
bullish and the up rate is 49.2%, so a permabull's expected hit rate is 0.492,
not 0.5. Scoring them against 0.5 would label every permabull "consistently
wrong" and the filter would be removing a posting style rather than a lack of
skill.

Departures from their paper, stated
------------------------------------
They fix the number removed at 200 out of 330,000 users. We have 299,355
authors, so 200 is a comparable fraction, but a single fixed number invites the
objection that it was chosen. The number removed is therefore SWEPT and the
whole curve reported, with 200 marked as their value. That is this repository's
report-all rule rather than a departure from their finding.

Horizons run to 60 days rather than their 149. Tier A ends in January 2023 and
longer horizons lose too much of the test window to be worth reporting.

Point-in-time
-------------
An author is judged on calls resolved strictly before a quarterly cutoff, and
removed (or not) from the signal for the following quarter only.

Usage:
    python r3_bouadjenek.py --self-test
    python r3_bouadjenek.py --build
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparable_metrics as cm                                  # noqa: E402
from a2_level_vs_spread import cluster_boot_auc                  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
OUT = ART / "r3_bouadjenek.csv"

CUTOFFS = ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
           "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
           "2023-01-01"]
REMOVE_K = [0, 50, 200, 500, 2000, 10000]     # 200 is their value
PAPER_K = 200
HORIZONS = [4, 10, 20, 40, 60]
PAPER_HORIZONS = [4, 20]
MIN_CALLS = 20
MIN_POSTS = 250
SMOOTH = cm.SMOOTH_K
CHUNK = 500_000


def load(conn):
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

    u = np.empty(n, np.int32); d = np.empty(n, np.int32)
    t = np.empty(n, np.int32); b = np.empty(n, np.int8)
    h = np.empty(n, np.int8); up = np.empty(n, np.int8)
    cur = conn.execute("SELECT user_id, reference_date, ticker, sentiment, "
                       "hit, direction FROM message_labels")
    i = 0
    while True:
        rows = cur.fetchmany(CHUNK)
        if not rows:
            break
        for uid, dd, tk, sent, hit, dirn in rows:
            u[i] = us_c[uid]; d[i] = dt_c[dd]; t[i] = tk_c[tk]
            b[i] = 1 if sent == "Bullish" else 0
            h[i] = hit; up[i] = 1 if dirn == "up" else 0
            i += 1
    assert i == n
    return tickers, np.array(dates), u, d, t, b, h, up


def pmi_scores(u, b, h, up, mask, n_users):
    """Per-author PMI between their calls and the outcomes, on `mask` only.

    Expected-under-independence uses the author's own bullish share against the
    period's up rate, so a permabull is scored against 0.492 rather than 0.5.
    """
    uu, bb, hh = u[mask], b[mask].astype(np.float64), h[mask].astype(np.float64)
    p_up = float(up[mask].mean())
    cnt = np.bincount(uu, minlength=n_users).astype(np.float64)
    hits = np.bincount(uu, weights=hh, minlength=n_users)
    bulls = np.bincount(uu, weights=bb, minlength=n_users)
    with np.errstate(divide="ignore", invalid="ignore"):
        obs = hits / cnt
        p_b = bulls / cnt
        exp = p_b * p_up + (1 - p_b) * (1 - p_up)
        pmi = np.log(np.maximum(obs, 1e-6) / np.maximum(exp, 1e-6))
    pmi[cnt < MIN_CALLS] = np.nan
    return pmi, cnt


def build_signal(tickers, dates, u, d, t, b, h, up, k_remove):
    """The crowd signal with the k worst authors removed, point-in-time."""
    n_users = int(u.max()) + 1
    drop = np.zeros(len(u), bool)
    removed_per_cut = []
    for i in range(len(CUTOFFS) - 1):
        c_i = int(np.searchsorted(dates, CUTOFFS[i]))
        n_i = int(np.searchsorted(dates, CUTOFFS[i + 1]))
        prior = d < c_i
        span = (d >= c_i) & (d < n_i)
        if not prior.any() or not span.any() or k_remove == 0:
            continue
        pmi, cnt = pmi_scores(u, b, h, up, prior, n_users)
        elig = np.flatnonzero(np.isfinite(pmi))
        if elig.size == 0:
            continue
        worst = elig[np.argsort(pmi[elig], kind="mergesort")[:k_remove]]
        bad = np.zeros(n_users, bool)
        bad[worst] = True
        drop |= span & bad[u]
        removed_per_cut.append(len(worst))

    keep = ~drop
    key = t[keep].astype(np.int64) * len(dates) + d[keep]
    uk, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    bul = np.bincount(inv, weights=b[keep].astype(np.float64))
    sig = pd.DataFrame({
        "ticker": [tickers[int(x) // len(dates)] for x in uk],
        "date": [dates[int(x) % len(dates)] for x in uk],
        "post_count": cnt.astype(int),
        "crowd": bul / cnt})
    return sig, int(drop.sum()), (int(np.mean(removed_per_cut))
                                  if removed_per_cut else 0)


def prep(sig, px):
    d = sig.merge(px, on=["ticker", "date"], how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    d["sig"] = d.groupby("ticker", sort=False)["crowd"].transform(
        lambda x: x.rolling(SMOOTH, min_periods=max(2, SMOOTH // 2)).mean())
    d = d[(d.post_count >= MIN_POSTS) & (d.date >= cm.SPLIT) & d.sig.notna()]
    return d.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--boot", type=int, default=800)
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    print("loading")
    tickers, dates, u, d, t, b, h, up = load(conn)
    print(f"{len(u):,} calls, {int(u.max())+1:,} authors, "
          f"up rate {up.mean():.4f}, bullish share {b.mean():.4f}")

    px = cm.load_prices().sort_values(["ticker", "date"]).reset_index(drop=True)
    g = px.groupby("ticker", sort=False)["close"]
    for hz in HORIZONS:
        fwd = g.shift(-hz)
        px[f"ret_{hz}"] = fwd / px["close"] - 1.0
        px[f"up_{hz}"] = np.where(px[f"ret_{hz}"].isna(), np.nan,
                                  (px[f"ret_{hz}"] > 0).astype(float))

    rows = []
    for k in REMOVE_K:
        sig, dropped, per_cut = build_signal(tickers, dates, u, d, t, b, h,
                                             up, k)
        dd = prep(sig, px)
        tag = "  <-- their value" if k == PAPER_K else ""
        print(f"\n{'=' * 94}")
        print(f"REMOVE {k:,} worst authors per quarter{tag}")
        print(f"  {dropped:,} calls dropped ({100*dropped/len(u):.2f}%), "
              f"{len(dd):,} ticker-days remain")
        print(f"{'=' * 94}")
        print(f"  {'h':>4} {'':1}{'AUC':>9}{'p':>8}{'acc':>9}{'maj':>8}"
              f"{'P@5':>9}{'P@10':>9}{'P@50':>9}{'n':>8}")
        for hz in HORIZONS:
            tgt = f"up_{hz}"
            s = dd[dd[tgt].notna()]
            if len(s) < 300:
                continue
            r = cluster_boot_auc(s, "sig", tgt, n_boot=a.boot)
            pk = cm.precision_at_k(s, "sig", tgt, ks=[5, 10, 50])
            thr = s["sig"].median()
            acc = ((s["sig"] > thr).astype(int) == s[tgt]).mean()
            maj = max(s[tgt].mean(), 1 - s[tgt].mean())
            star = "*" if hz in PAPER_HORIZONS else " "
            print(f"  {hz:>4} {star}{r['auc']:>9.4f}{r['p']:>8.3f}"
                  f"{acc:>9.4f}{maj:>8.4f}"
                  f"{pk['prec_top5']:>9.4f}{pk['prec_top10']:>9.4f}"
                  f"{pk['prec_top50']:>9.4f}{len(s):>8,}")
            rows.append(dict(k_removed=k, horizon=hz, n=len(s), accuracy=acc,
                             majority=maj, **r, **pk))
    ART.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\n* = a horizon Bouadjenek report. They find self-labelled "
          f"sentiment at about 52% accuracy at 4 days,")
    print(f"  decaying to chance beyond 20 days, and get roughly FOUR accuracy "
          f"points from user filtering.")
    print(f"wrote {OUT}")


def self_test():
    """PMI must separate a genuinely contrarian author from a permabull.

    PERMABULL  always bullish, hit rate equal to the up rate. No skill, but no
               anti-skill either. Must NOT be flagged as consistently wrong.
    WRONG      calls the direction and is wrong nearly every time. Must be
               flagged.
    RIGHT      calls the direction and is right nearly every time.

    The permabull case is the one that matters. 73.4% of all calls in this data
    are bullish and the up rate is 49.2%, so scoring authors against a flat 50%
    would rank every permabull as consistently wrong and the filter would strip
    out a posting style instead of a lack of skill.
    """
    rng = np.random.default_rng(3)
    n = 400
    up = rng.integers(0, 2, n * 3).astype(np.int8)
    u = np.repeat([0, 1, 2], n).astype(np.int32)
    b = np.empty(n * 3, np.int8)
    h = np.empty(n * 3, np.int8)
    for k, who in enumerate(("permabull", "wrong", "right")):
        sl = slice(k * n, (k + 1) * n)
        if who == "permabull":
            b[sl] = 1
            h[sl] = up[sl]                       # right exactly when it rose
        elif who == "wrong":
            b[sl] = 1 - up[sl]                   # says the opposite
            h[sl] = 0
        else:
            b[sl] = up[sl]
            h[sl] = 1
    mask = np.ones(n * 3, bool)
    pmi, cnt = pmi_scores(u, b, h, up, mask, 3)
    names = ["permabull", "wrong", "right"]
    for i, nm in enumerate(names):
        print(f"   {nm:<11} calls {int(cnt[i]):>4}  "
              f"bullish share {b[u==i].mean():.2f}  "
              f"hit rate {h[u==i].mean():.3f}  PMI {pmi[i]:+.4f}")
    order = [names[i] for i in np.argsort(pmi)]
    print(f"\n   ranked worst to best: {', '.join(order)}")
    assert order[0] == "wrong", \
        "the consistently wrong author was not ranked worst"
    assert order[-1] == "right", \
        "the consistently right author was not ranked best"
    assert abs(pmi[0]) < 0.05, \
        f"the permabull scored {pmi[0]:+.4f} instead of about zero. Scoring " \
        f"against a flat 50% would strip out a posting style rather than a " \
        f"lack of skill"
    print("   PASS: the permabull sits at zero, so the filter removes authors")
    print("   who are WRONG rather than authors who are merely always bullish")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
