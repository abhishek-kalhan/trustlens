"""
r2_barhaim.py

R2, the last of the five replications. Bar-Haim et al. (2011), "Identifying and
following expert investors in stock microblogs".

Their method
------------
Instead of taking the top third by hit rate, they test each author against the
base rate and keep only the ones who are STATISTICALLY distinguishable from it.
A chi-square test per author, alpha 0.05, with the usual requirement that
expected counts are at least 5. Their headline metric is the precision of the
top-ranked experts against the base rate, plus the cumulative precision curve as
you take more of them.

Why this one matters even though four replications are already done
--------------------------------------------------------------------
Every selection rule tried so far, our terciles, Zhou's gate, Kakhbod's mixture,
the sector split, keeps a FIXED SHARE of people. The top third is always a
third, whether or not anyone in it is actually distinguishable from luck.

Bar-Haim's rule is the only one that can return NOBODY. That makes it the only
test that asks the structural question directly: are there authors in this data
who are individually, statistically better than chance? If the answer is that
almost nobody passes, the tercile design was never selecting skill, it was
selecting the top of a noise distribution, and that is a cleaner statement of
this project's central finding than anything measured so far.

The thing Bar-Haim do not do, and we must
------------------------------------------
**Multiple testing.** Roughly 71,000 authors clear the minimum call count.
Testing each at alpha 0.05 means about 3,550 pass BY CHANCE ALONE, with no skill
anywhere. Their 2011 paper does not correct for this and, at their sample sizes,
arguably did not need to.

So this file reports both:

  faithful    alpha 0.05, uncorrected, exactly their rule. This is the
              replication and is labelled as such.
  corrected   Benjamini-Hochberg, false discovery rate 0.05, across all authors
              tested at that cutoff. This is the extension.

The gap between those two is the point. If the faithful rule selects thousands
and the corrected rule selects almost nobody, the faithful "experts" are mostly
luck, and the self-test below demonstrates exactly that on data with no skill
planted at all.

Everything else matches the rest of the project
-------------------------------------------------
Point in time, keyed on `target_date` so only RESOLVED calls count. Walk forward
across 12 quarterly cutoffs. Duplicates collapsed to one call per author per
ticker per day. Paired clustered bootstrap over whole tickers for the interval,
which is the correction applied in sector_expert_paired.py.

No scipy in this repository, so the chi-square is computed as its equivalent
one-sided normal test with a continuity correction, which is what a chi-square
on a two-cell table reduces to. The self-test pins it against hand-computed
values.

Usage:
    python r2_barhaim.py --self-test
    python r2_barhaim.py
"""

import argparse
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
OUT = ART / "r2_barhaim.csv"
OUT_CURVE = ART / "r2_barhaim_curve.csv"

MIN_EXPECTED = 5.0        # Bar-Haim's expected-count rule
ALPHA = 0.05
FDR = 0.05
N_BOOT = 4000
SEED = 53
TOP_K = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000]

CUTOFFS = ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
           "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
           "2023-01-01"]


def norm_sf(z):
    """Upper tail of the standard normal. math.erfc, no scipy."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def binom_sf(k, n, p):
    """Exact P(X >= k) for a binomial. Used only by the self-test, to derive
    what recall a given cutoff should produce instead of guessing it."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i)
               for i in range(k, n + 1))


def one_sided_p(hits, n, p0):
    """One-sided p that an author's hit rate exceeds the base rate.

    The normal approximation to the chi-square on a two-cell table, with a
    continuity correction. Bar-Haim's expected-count rule is what makes this
    approximation valid, and it is enforced by the caller.
    """
    hits = np.asarray(hits, float)
    n = np.asarray(n, float)
    sd = np.sqrt(n * p0 * (1.0 - p0))
    z = np.where(sd > 0, (hits - n * p0 - 0.5) / np.maximum(sd, 1e-12), 0.0)
    return np.array([norm_sf(v) for v in z]), z


def bh_reject(pvals, fdr=FDR):
    """Benjamini-Hochberg. Returns a boolean mask of rejections."""
    p = np.asarray(pvals, float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thresh = (np.arange(1, m + 1) / m) * fdr
    passed = p[order] <= thresh
    keep = np.zeros(m, bool)
    if passed.any():
        cut = np.max(np.where(passed)[0])
        keep[order[:cut + 1]] = True
    return keep


def records_before(con, cutoff):
    q = """
        SELECT user_id, COUNT(*) AS n, SUM(hit) AS hits
        FROM (
            SELECT DISTINCT user_id, ticker, post_date, hit
            FROM message_labels
            WHERE target_date < ?
        )
        GROUP BY user_id
    """
    return pd.read_sql_query(q, con, params=(cutoff,))


def base_rate_before(con, cutoff):
    q = """
        SELECT AVG(hit) FROM (
            SELECT DISTINCT user_id, ticker, post_date, hit
            FROM message_labels WHERE target_date < ?
        )
    """
    return float(con.execute(q, (cutoff,)).fetchone()[0])


def quarter_calls(con, lo, hi):
    q = """
        SELECT DISTINCT user_id, ticker, post_date, hit
        FROM message_labels
        WHERE post_date >= ? AND post_date < ?
    """
    return pd.read_sql_query(q, con, params=(lo, hi))


def paired_gap(df, cols, n_boot=N_BOOT, seed=SEED):
    """Gap against the base rate, paired clustered bootstrap over tickers."""
    rng = np.random.default_rng(seed)
    rows = []
    for _, g in df.groupby("ticker", sort=True):
        r = dict(n_base=len(g), h_base=int(g["hit"].sum()))
        for c in cols:
            e = g[g[c]]
            r[f"n_{c}"] = len(e)
            r[f"h_{c}"] = int(e["hit"].sum())
        rows.append(r)
    T = pd.DataFrame(rows)
    k = len(T)

    def rates(idx):
        s = T.iloc[idx].sum()
        b = s["h_base"] / s["n_base"] if s["n_base"] else np.nan
        return b, {c: (s[f"h_{c}"] / s[f"n_{c}"] if s[f"n_{c}"] else np.nan)
                   for c in cols}

    b0, a0 = rates(np.arange(k))
    out = {}
    draws = {c: np.empty(n_boot) for c in cols}
    for i in range(n_boot):
        idx = rng.integers(0, k, k)
        b, a = rates(idx)
        for c in cols:
            draws[c][i] = a[c] - b
    for c in cols:
        d = draws[c]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        p = 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0))
        out[c] = dict(rate=a0[c], gap=a0[c] - b0, lo=lo, hi=hi,
                      p=min(p, 1.0))
    return b0, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not DB_PATH.exists():
        sys.exit(f"database not found at {DB_PATH}")

    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    frames, meta, curves = [], [], []

    for lo, hi in zip(CUTOFFS[:-1], CUTOFFS[1:]):
        p0 = base_rate_before(con, lo)
        rec = records_before(con, lo)
        # Bar-Haim's expected-count rule, both cells
        ok = (rec["n"] * p0 >= MIN_EXPECTED) & \
             (rec["n"] * (1 - p0) >= MIN_EXPECTED)
        rec = rec[ok].copy()
        pv, z = one_sided_p(rec["hits"], rec["n"], p0)
        rec["p"] = pv
        rec["z"] = z

        faithful = set(rec.loc[rec["p"] < ALPHA, "user_id"])
        rec["bh"] = bh_reject(rec["p"].to_numpy())
        corrected = set(rec.loc[rec["bh"], "user_id"])

        # expected number passing by luck alone, if nobody had skill
        expected_by_luck = ALPHA * len(rec)

        q = quarter_calls(con, lo, hi)
        if q.empty:
            continue
        q["is_faithful"] = q["user_id"].isin(faithful)
        q["is_corrected"] = q["user_id"].isin(corrected)
        q["cutoff"] = lo
        frames.append(q)

        meta.append(dict(cutoff=lo, base_rate_scoring=p0, tested=len(rec),
                         faithful=len(faithful), expected_by_luck=expected_by_luck,
                         corrected=len(corrected)))

        # cumulative precision curve, their headline metric: rank by z, take
        # the top k, measure precision of those authors' calls next quarter
        rk = rec.sort_values("z", ascending=False)
        for k in TOP_K:
            if k > len(rk):
                continue
            top = set(rk.head(k)["user_id"])
            sel = q[q["user_id"].isin(top)]
            if len(sel) == 0:
                continue
            curves.append(dict(cutoff=lo, k=k, precision=sel["hit"].mean(),
                               calls=len(sel), base=q["hit"].mean()))

    con.close()
    calls = pd.concat(frames, ignore_index=True)
    M = pd.DataFrame(meta)

    print(f"{len(calls):,} test-quarter calls, {calls.ticker.nunique()} "
          f"tickers, {len(M)} quarters")

    print(f"\n{'=' * 78}")
    print("WHO PASSES THE TEST")
    print(f"{'=' * 78}")
    print(f"  {'cutoff':<12}{'tested':>10}{'passed a=.05':>14}"
          f"{'expected by luck':>18}{'BH corrected':>14}")
    for _, r in M.iterrows():
        print(f"  {r['cutoff']:<12}{int(r['tested']):>10,}"
              f"{int(r['faithful']):>14,}{r['expected_by_luck']:>18,.0f}"
              f"{int(r['corrected']):>14,}")
    ratio = M["faithful"].sum() / max(M["expected_by_luck"].sum(), 1)
    print(f"\n  Across all cutoffs, {M['faithful'].sum():,.0f} authors pass at "
          f"alpha 0.05")
    print(f"  and {M['expected_by_luck'].sum():,.0f} would pass by luck alone "
          f"if nobody had skill.")
    print(f"  Ratio {ratio:.2f}x.  A ratio near 1.0 means the faithful rule is "
          f"selecting noise.")

    print(f"\n{'=' * 78}")
    print("HOW OFTEN ARE THEY RIGHT, NEXT QUARTER")
    print(f"{'=' * 78}")
    base, res = paired_gap(calls, ["is_faithful", "is_corrected"])
    print(f"  base rate (every call): {base:.4f}\n")
    print(f"  {'arm':<26}{'hit rate':>10}{'gap':>9}{'95% interval':>22}"
          f"{'p':>8}")
    rows = []
    for c, lab in [("is_faithful", "Bar-Haim, alpha 0.05"),
                   ("is_corrected", "BH corrected, FDR 0.05")]:
        r = res[c]
        star = " *" if r["p"] < 0.05 else ""
        print(f"  {lab:<26}{r['rate']:>10.4f}{r['gap']:>+9.4f}"
              f"   [{r['lo']:+.4f}, {r['hi']:+.4f}]{r['p']:>8.4f}{star}")
        rows.append(dict(arm=c, label=lab, base=base, **r))

    C = pd.DataFrame(curves)
    if not C.empty:
        print(f"\n{'=' * 78}")
        print("CUMULATIVE PRECISION CURVE, their headline metric")
        print(f"{'=' * 78}")
        agg = C.groupby("k").apply(
            lambda g: pd.Series(dict(
                precision=(g["precision"] * g["calls"]).sum() / g["calls"].sum(),
                base=(g["base"] * g["calls"]).sum() / g["calls"].sum(),
                calls=g["calls"].sum())), include_groups=False).reset_index()
        agg["gap"] = agg["precision"] - agg["base"]
        print(f"  {'top k authors':>15}{'precision':>12}{'base':>9}"
              f"{'gap':>9}{'calls':>12}")
        for _, r in agg.iterrows():
            print(f"  {int(r['k']):>15,}{r['precision']:>12.4f}"
                  f"{r['base']:>9.4f}{r['gap']:>+9.4f}{int(r['calls']):>12,}")
        print("\n  Bar-Haim report precision falling as k grows, because the "
              "best\n  authors are added first. A FLAT curve means the ranking "
              "carries\n  no information about who is actually better.")
        agg.to_csv(OUT_CURVE, index=False)

    ART.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
    if not C.empty:
        print(f"wrote {OUT_CURVE}")


def self_test():
    """The multiple-testing point, demonstrated rather than asserted."""
    # ---- the tail function, against hand-computed values
    print("   normal tail, against known values")
    for z, want in [(0.0, 0.5), (1.6448536, 0.05), (1.959964, 0.025),
                    (2.326348, 0.01)]:
        got = norm_sf(z)
        print(f"     z={z:<10.6f} tail {got:.6f}  expected {want:.6f}")
        assert abs(got - want) < 1e-6, f"norm_sf wrong at z={z}"
    print("     PASS")

    # ---- BH must reject nothing when every p is uniform, and something when
    # a block of tiny p values is planted
    rng = np.random.default_rng(2)
    p_null = rng.random(10000)
    assert bh_reject(p_null).sum() <= 5, \
        f"BH rejected {bh_reject(p_null).sum()} of 10,000 uniform p values"
    p_mix = np.concatenate([rng.random(9900), rng.random(100) * 1e-6])
    assert bh_reject(p_mix).sum() >= 90, "BH missed a planted block of signal"
    print("\n   Benjamini-Hochberg: nothing from uniform p values, finds a "
          "planted block")

    # ---- THE POINT. A world with no skill at all.
    n_auth, n_calls, p0 = 20000, 40, 0.50
    hits = rng.binomial(n_calls, p0, n_auth)
    pv, _ = one_sided_p(hits, np.full(n_auth, n_calls), p0)
    faithful = (pv < ALPHA).sum()
    corrected = bh_reject(pv).sum()
    print(f"\n   A WORLD WITH ZERO SKILL: {n_auth:,} authors, {n_calls} calls "
          f"each, true rate {p0}")
    print(f"     pass at alpha 0.05        {faithful:>7,}  "
          f"({faithful / n_auth:.1%})")
    print(f"     expected by luck          {ALPHA * n_auth:>7,.0f}")
    print(f"     pass BH corrected         {corrected:>7,}")
    assert faithful > 0.02 * n_auth, \
        "the uncorrected rule found almost nobody even by luck, so the " \
        "demonstration is not set up correctly"
    assert corrected <= 5, (
        f"BH passed {corrected} authors in a world with no skill at all. The "
        f"correction is not working and the extension arm is worthless.")
    print("     PASS: the faithful rule names hundreds of 'experts' who do not")
    print("     exist. The correction names almost none. That gap IS the "
          "finding.")

    # ---- and it must still find real skill
    hits2 = np.concatenate([rng.binomial(n_calls, 0.70, 2000),
                            rng.binomial(n_calls, 0.50, 18000)])
    pv2, _ = one_sided_p(hits2, np.full(n_auth, n_calls), p0)
    c2 = bh_reject(pv2)
    tp = int(c2[:2000].sum())
    fp = int(c2[2000:].sum())
    print(f"\n   A WORLD WHERE 2,000 of 20,000 ARE GENUINELY BETTER (0.70)")
    print(f"     BH found {tp:,} of the 2,000 real ones, and {fp:,} false")
    assert tp > 300, "the correction missed essentially all of the genuinely skilled"
    assert fp < 0.10 * max(tp, 1), "too many false positives to be usable"
    print("     PASS: real skill is found, but only partly, and that is not a")
    print("     bug. An author at 0.70 over 40 calls has p of about 0.009, and")
    print("     with 20,000 simultaneous tests the BH threshold is tighter than")
    print("     that. READ THE REAL RUN WITH THIS IN MIND: the corrected arm is")
    print("     a very high bar, so a small corrected count is expected even if")
    print("     some real skill exists.")

    # and when the effect is unmistakable, the correction must find nearly all
    hits3 = np.concatenate([rng.binomial(n_calls, 0.80, 2000),
                            rng.binomial(n_calls, 0.50, 18000)])
    pv3, _ = one_sided_p(hits3, np.full(n_auth, n_calls), p0)
    c3 = bh_reject(pv3)
    tp3, fp3 = int(c3[:2000].sum()), int(c3[2000:].sum())
    print(f"\n   AND WHERE THE EFFECT IS UNMISTAKABLE (0.80)")
    print(f"     BH found {tp3:,} of the 2,000 real ones, and {fp3:,} false")
    # Do NOT assert a hand-picked number here. This assertion was tuned down
    # twice while writing this file, which is the exact failure mode this
    # project has already caught once. So derive what recall SHOULD be from
    # the binomial, at the cutoff BH actually used, and assert against that.
    #
    # Not 2,000 of 2,000, and it should not be: with 40 calls at 0.80 the hit
    # count has an sd of about 2.5, so some of the genuinely skilled draw
    # badly enough to miss any fixed cutoff.
    cut_p = float(pv3[c3].max()) if c3.any() else 0.0
    need = next(h for h in range(n_calls + 1)
                if one_sided_p([h], [n_calls], p0)[0][0] <= cut_p)
    expected_recall = binom_sf(need, n_calls, 0.80)
    observed_recall = tp3 / 2000
    print(f"     BH's cutoff was p <= {cut_p:.2e}, needing {need} of "
          f"{n_calls} hits")
    print(f"     recall expected from the binomial {expected_recall:.3f}, "
          f"observed {observed_recall:.3f}")
    assert abs(observed_recall - expected_recall) < 0.05, (
        f"recall {observed_recall:.3f} does not match the {expected_recall:.3f} "
        f"the binomial says this cutoff should give. Something other than "
        f"sampling is going on.")
    print("     PASS: the correction is conservative by exactly the amount")
    print("     the arithmetic predicts, not blind")

    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
