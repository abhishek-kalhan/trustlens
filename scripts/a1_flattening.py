"""
a1_flattening.py

A1 diagnostic: is the aggregation step flattening the signal? (advisor redirect,
work list A, item A1)

The question
------------
Every ticker-day signal in daily_signal_pit is an average over that day's posts.
MANA-Net (Wang and Ma, 2024) call it sentiment homogenization: average enough
items together and every day's number drifts toward the same middle value. They
report their aggregated series losing over 80% of its spread. If that is
happening here, high-volume ticker-days all look alike, and no improvement to
the trust score can fix it, because the damage happens after the score is used.

This matters for this project specifically because the registered result is
measured only on ticker-days with 100 or more posts. Those are exactly the days
most exposed to homogenization.

Why a raw SD-vs-posts plot is not enough
-----------------------------------------
signal_unweighted is bull / post_count, a sample proportion. Its spread is
GUARANTEED to fall as post_count rises, because sampling noise averages out at
1/sqrt(n). Seeing the spread fall on busy days therefore proves nothing on its
own: it is what a perfectly healthy averaging step also does.

The decomposition used here:

    Var(observed) = Var(true) + E[Var(sampling noise)]

with the noise term estimated from the binomial form p(1-p)/n, using each row's
own n and its own observed proportion. Subtracting it leaves an estimate of the
real day-to-day variation the signal is carrying.

    - noise SD falls with posts, true SD flat   -> averaging is working. It is
      removing noise, not signal. A1 comes back negative and the plan is
      unchanged.
    - true SD also falls with posts             -> genuine homogenization. Busy
      days really do look alike and the aggregation step is the problem, not
      the trust score.

Caveat recorded rather than hidden: p(1-p)/n assumes the calls on a ticker-day
are independent draws. They are not, because authors on the same day react to
the same news. Real sampling noise is therefore LARGER than this estimate, so
the noise correction here is conservative. It under-corrects, which biases the
result toward finding homogenization. If the corrected SD comes back flat under
a conservative correction, that conclusion is safe.

Signals measured
-----------------
    signal_unweighted   the plain crowd bullish share      n = post_count
    signal_top          the trusted tercile's share        n = n_top
    spread_top_bot      the registered signal              n_top and n_bot

Both raw (one day) and as the registered 20-day trailing per-ticker mean, since
the H2 test operates on the smoothed version, not the raw column.

Also reported per bucket:
    - pooled SD (across all ticker-days), and within-ticker SD (each ticker
      demeaned first). The pooled figure mixes in the fact that busy tickers are
      different tickers; the within-ticker figure does not, and is the one to
      read.

Writes artifacts/a1_flattening.csv. Reads only. Nothing is written to the
database.

Usage:
    python a1_flattening.py
    python a1_flattening.py --self-test
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "trustlens.db"
OUT = ROOT / "artifacts" / "a1_flattening.csv"

MIN_CALLS = 10          # registered configuration
SMOOTH_K = 20           # registered trailing window, matches tune.py
HIGH_ATTENTION = 100    # registered min_posts filter
MIN_N = 5               # below this the noise estimate is unusable, drop the row

# Post-count buckets. Edges chosen to straddle the registered 100-post cut so
# the comparison either side of it is visible.
EDGES = [1, 10, 25, 50, 100, 250, 500, 1000, np.inf]
LABELS = ["1-9", "10-24", "25-49", "50-99", "100-249",
          "250-499", "500-999", "1000+"]


def load(db=DB):
    """daily_signal_pit at the registered min_calls, days with at least one post."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    df = pd.read_sql_query(
        """
        SELECT ticker, date, post_count, scored_count, scored_share,
               signal_unweighted, signal_top, signal_bot,
               n_top, n_bot, flag_empty_day,
               flag_top_fallback, flag_bot_fallback
        FROM daily_signal_pit
        WHERE min_calls = ?
        ORDER BY ticker, date
        """,
        con, params=(MIN_CALLS,))
    con.close()
    return df


def add_columns(df):
    """Signals, and the binomial noise variance attached to each one."""
    d = df.copy()
    d["spread_top_bot"] = d["signal_top"] - d["signal_bot"]

    # Noise variance per row, from each row's own proportion and own n.
    #
    # Divisor is (n - 1), not n. The plug-in p_hat(1-p_hat)/n is biased low by a
    # factor (n-1)/n, so it under-corrects exactly where n is small, which would
    # leave residual noise sitting in the small-n buckets and read as if those
    # buckets carried more real signal. p_hat(1-p_hat)/(n-1) is unbiased for
    # Var(p_hat). The self-test's flat case fails without this.
    #
    # Rows with fewer than MIN_N calls are dropped for that signal rather than
    # estimated: at n = 1 the plug-in noise estimate is identically zero, which
    # is not a small error but a guaranteed wrong one.
    def nv(p, n):
        n = np.asarray(n, float)
        p = np.asarray(p, float)
        return np.where(n >= MIN_N, p * (1.0 - p) / np.maximum(n - 1, 1), np.nan)

    d["nv_signal_unweighted"] = nv(d["signal_unweighted"], d["post_count"])
    d["nv_signal_top"] = nv(d["signal_top"], d["n_top"])
    # a difference of two independent means: variances add
    d["nv_spread_top_bot"] = (nv(d["signal_top"], d["n_top"])
                              + nv(d["signal_bot"], d["n_bot"]))
    return d


def smooth(d, cols, k=SMOOTH_K):
    """Trailing per-ticker mean, today included, exactly as tune.smoothed does.

    The noise variance of a k-day trailing mean of independent daily means is
    (mean of the daily noise variances) / k, so the noise columns are smoothed
    the same way and then divided by the realised window length."""
    out = d.copy()
    g = out.groupby("ticker", sort=False)
    minp = max(2, k // 2)
    for c in cols:
        out[f"sm_{c}"] = g[c].transform(
            lambda s: s.rolling(k, min_periods=minp).mean())
        nvc = f"nv_{c}"
        eff = g[nvc].transform(
            lambda s: s.rolling(k, min_periods=minp).count())
        out[f"sm_nv_{c}"] = g[nvc].transform(
            lambda s: s.rolling(k, min_periods=minp).mean()) / eff
    return out


def decompose(sub, sig, nvcol, by_ticker):
    """One bucket, one signal: observed / noise / implied-true SD."""
    v = sub[sig].to_numpy(float)
    nv = sub[nvcol].to_numpy(float)
    ok = np.isfinite(v) & np.isfinite(nv)
    v, nv = v[ok], nv[ok]
    if v.size < 30:
        return None
    if by_ticker:
        # remove each ticker's own mean so the spread measured is day-to-day
        # within a ticker, not the difference between tickers
        tk = sub.loc[ok, "ticker"].to_numpy()
        s = pd.Series(v).groupby(tk)
        v = (pd.Series(v) - s.transform("mean").to_numpy()).to_numpy()
        obs_var = float(np.var(v, ddof=1))
    else:
        obs_var = float(np.var(v, ddof=1))
    noise_var = float(np.mean(nv))
    true_var = max(obs_var - noise_var, 0.0)
    return dict(
        n=int(v.size),
        observed_sd=np.sqrt(obs_var),
        noise_sd=np.sqrt(noise_var),
        true_sd=np.sqrt(true_var),
        noise_share=noise_var / obs_var if obs_var > 0 else np.nan,
    )


def table(d, signals, by_ticker, tag):
    rows = []
    d = d.copy()
    d["bucket"] = pd.cut(d["post_count"], bins=EDGES, labels=LABELS,
                         right=False, include_lowest=True)
    for sig, nvcol in signals:
        for b in LABELS:
            sub = d[d["bucket"] == b]
            if sub.empty:
                continue
            r = decompose(sub, sig, nvcol, by_ticker)
            if r is None:
                continue
            r.update(scope=tag, signal=sig, bucket=b,
                     median_posts=float(sub["post_count"].median()),
                     median_n_top=float(sub["n_top"].median()))
            rows.append(r)
    return pd.DataFrame(rows)


def collapse(tab, sig):
    """MANA-Net style: how much spread is lost going from sparse to busy days."""
    t = tab[tab["signal"] == sig].set_index("bucket")
    order = [b for b in LABELS if b in t.index]
    if len(order) < 2:
        return None
    lo, hi = order[0], order[-1]
    def pct(col):
        a, b = t.loc[lo, col], t.loc[hi, col]
        return 100.0 * (1 - b / a) if a > 0 else np.nan
    return dict(signal=sig, from_bucket=lo, to_bucket=hi,
                observed_collapse_pct=pct("observed_sd"),
                true_collapse_pct=pct("true_sd"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--db", default=str(DB))
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    raw = load(a.db)
    print(f"loaded {len(raw):,} ticker-days at min_calls={MIN_CALLS}, "
          f"{raw['ticker'].nunique()} tickers")

    # Rows where the top or bottom tier was empty fall back to the unweighted
    # value, which makes spread_top_bot exactly zero for a reason that has
    # nothing to do with homogenization. Those rows would fake a collapse.
    keep = ((raw["flag_empty_day"] == 0)
            & (raw["flag_top_fallback"] == 0)
            & (raw["flag_bot_fallback"] == 0))
    print(f"dropping {(~keep).sum():,} rows: empty days or tier fallbacks "
          f"({100*(~keep).mean():.1f}%), leaving {keep.sum():,}")
    d = add_columns(raw[keep].reset_index(drop=True))

    sig_cols = ["signal_unweighted", "signal_top", "spread_top_bot"]
    d = smooth(d, sig_cols)

    daily = [(c, f"nv_{c}") for c in sig_cols]
    smoothed = [(f"sm_{c}", f"sm_nv_{c}") for c in sig_cols]

    parts = [
        table(d, daily, by_ticker=False, tag="daily_pooled"),
        table(d, daily, by_ticker=True, tag="daily_within_ticker"),
        table(d, smoothed, by_ticker=False, tag="smoothed20_pooled"),
        table(d, smoothed, by_ticker=True, tag="smoothed20_within_ticker"),
    ]
    tab = pd.concat(parts, ignore_index=True)

    OUT.parent.mkdir(exist_ok=True)
    tab.to_csv(OUT, index=False)

    for scope in tab["scope"].unique():
        print(f"\n===== {scope} =====")
        t = tab[tab["scope"] == scope]
        for sig in t["signal"].unique():
            s = t[t["signal"] == sig]
            print(f"\n  {sig}")
            print("   bucket    n        med_posts  observed_sd  noise_sd   "
                  "true_sd    noise_share")
            for _, r in s.iterrows():
                print(f"   {r['bucket']:<9} {r['n']:<8,} {r['median_posts']:<10.0f} "
                      f"{r['observed_sd']:<12.4f} {r['noise_sd']:<10.4f} "
                      f"{r['true_sd']:<10.4f} {r['noise_share']:.2f}")
            c = collapse(s, sig)
            if c:
                print(f"   collapse {c['from_bucket']} -> {c['to_bucket']}: "
                      f"observed {c['observed_collapse_pct']:.1f}%, "
                      f"true {c['true_collapse_pct']:.1f}%")

    # the number the registered test actually ran on
    hi = d[d["post_count"] >= HIGH_ATTENTION]
    print(f"\nregistered slice (post_count >= {HIGH_ATTENTION}): {len(hi):,} rows, "
          f"{hi['ticker'].nunique()} tickers")
    print(f"  sm_spread_top_bot  SD {hi['sm_spread_top_bot'].std():.4f}  "
          f"IQR {hi['sm_spread_top_bot'].quantile(.75) - hi['sm_spread_top_bot'].quantile(.25):.4f}")
    print(f"  median n_top {hi['n_top'].median():.0f}, "
          f"median n_bot {hi['n_bot'].median():.0f}")
    print(f"\nwrote {OUT}")


def self_test():
    """Synthetic data with a known answer, no database.

    Case 1: true signal has constant spread, only sampling noise varies with n.
            The correction must return a flat true_sd.
    Case 2: the true signal itself is compressed on busy days.
            The correction must show true_sd falling.
    """
    rng = np.random.default_rng(0)
    for case in ("flat", "homogenized"):
        rows = []
        for n in (10, 40, 200, 1000):
            for _ in range(4000):
                spread = 0.10 if case == "flat" else 0.10 * (10 / n) ** 0.5
                p = np.clip(0.5 + rng.normal(0, spread), 0.01, 0.99)
                bull = rng.binomial(n, p)
                rows.append((f"T{n}", n, bull / n))
        df = pd.DataFrame(rows, columns=["ticker", "post_count",
                                         "signal_unweighted"])
        df["nv_unweighted"] = (df["signal_unweighted"]
                               * (1 - df["signal_unweighted"])
                               / (df["post_count"] - 1))
        df["bucket"] = pd.cut(df["post_count"], bins=EDGES, labels=LABELS,
                              right=False, include_lowest=True)
        got = []
        for b in LABELS:
            sub = df[df["bucket"] == b]
            if len(sub) < 30:
                continue
            r = decompose(sub, "signal_unweighted", "nv_unweighted", False)
            got.append((b, r["observed_sd"], r["true_sd"]))
        print(f"\ncase {case}")
        for b, o, t in got:
            print(f"   {b:<9} observed {o:.4f}  true {t:.4f}")
        tsd = [t for _, _, t in got]
        drop = 1 - tsd[-1] / tsd[0]
        if case == "flat":
            assert abs(drop) < 0.10, f"flat case leaked: true_sd fell {drop:.1%}"
            print("   PASS: true_sd flat, noise removed correctly")
        else:
            assert drop > 0.50, f"homogenized case missed: only {drop:.1%}"
            print(f"   PASS: true_sd fell {drop:.1%}, homogenization detected")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
