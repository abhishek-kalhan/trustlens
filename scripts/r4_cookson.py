"""
r4_cookson.py

R4: replicate Cookson, Lu, Mullins and Niessner (2024, JFE), "The social
signal", on our data.

Why this one
------------
Two reasons, and the second matters more.

Their related-work role in this project is as the paper that CONTRADICTS our
contrarian finding: they report StockTwits sentiment predicting POSITIVE
next-day returns at +5.8 bps per standard deviation, t = 4.83. Running their
exact specification is how that tension gets resolved rather than described.

And their own paper contains the reconciliation. They also find ATTENTION
predicts negative next-day returns at -14.3 bps, t = -2.75, which is a larger
and more significant effect than their sentiment result. Our design conditions
on high-attention days. So their two findings together may be our finding.

Their method
------------
They do not weight users at all. They split users into groups and keep the
groups as PARALLEL SERIES, then regress next-day abnormal return on the
standardised signal. That is the old item A10, which was never run.

Their standard errors are double-clustered by firm and by date, via block
bootstrap following Thompson (2011), 1,000 replications.

Two-way clustering, and why it is not optional here
-----------------------------------------------------
Ticker-days are correlated two ways at once. The same ticker on different days
is correlated through the ticker, and different tickers on the same day are
correlated through the market. Ordinary standard errors assume neither, and
one-way clustering fixes only one of them.

This file uses the Cameron, Gelbach and Miller estimator:

    V_twoway = V_ticker + V_date - V_ticker_and_date

which is the analytic equivalent of what Thompson's block bootstrap
approximates. The self-test checks it against naive OLS on data with planted
clustering, where naive standard errors are known to be far too small.

Everything else in this project resamples whole tickers, which handles the
ticker dimension only. This is the first test here that handles both.

Horizons
--------
Their specification is next-day. Reported first and marked as the replication.
Twenty days is reported alongside as an extension, because that is where our
own effect lives, and labelled as such.

Usage:
    python r4_cookson.py --self-test
    python r4_cookson.py --build
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparable_metrics as cm                                  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "r4_cookson.csv"

HORIZONS = [1, 20]
PAPER_HORIZON = 1
SMOOTH = 1          # Cookson do not smooth; the daily signal is the regressor
MIN_POSTS = 0       # they do not condition on attention either


def ols_twoway(y, X, cl1, cl2):
    """OLS with standard errors double-clustered on two dimensions.

    Cameron, Gelbach and Miller: V = V(cl1) + V(cl2) - V(cl1 x cl2). Each term
    is the usual cluster-robust sandwich. Subtracting the intersection stops
    the overlap being counted twice.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b

    def meat(groups):
        g = pd.factorize(groups)[0]
        M = np.zeros((k, k))
        Xe = X * e[:, None]
        # sum over clusters of (sum_i x_i e_i)(sum_i x_i e_i)'
        agg = np.zeros((g.max() + 1, k))
        np.add.at(agg, g, Xe)
        M = agg.T @ agg
        return XtX_inv @ M @ XtX_inv

    both = pd.factorize(pd.Series(cl1).astype(str) + "|" +
                        pd.Series(cl2).astype(str))[0]
    V = meat(cl1) + meat(cl2) - meat(both)
    # a two-way estimate can come out slightly non-positive-definite; floor the
    # diagonal rather than return a negative variance
    se = np.sqrt(np.maximum(np.diag(V), 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, b / se, np.nan)
    return b, se, t


def r_squared(y, X, b):
    y = np.asarray(y, float)
    resid = y - np.asarray(X, float) @ b
    ss_t = ((y - y.mean()) ** 2).sum()
    return 1 - (resid ** 2).sum() / ss_t if ss_t > 0 else np.nan


def build_panel():
    """Ticker-day panel: the four parallel series, plus abnormal returns."""
    px = cm.load_prices().sort_values(["ticker", "date"]).reset_index(drop=True)
    g = px.groupby("ticker", sort=False)["close"]
    for h in HORIZONS:
        fwd = g.shift(-h)
        px[f"ret_{h}"] = fwd / px["close"] - 1.0
        # abnormal = in excess of an equal-weight index of the same 38 tickers
        px[f"abn_{h}"] = px[f"ret_{h}"] - px.groupby("date")[f"ret_{h}"].transform("mean")

    s = pd.read_csv(ART / "a3a7_signal_control.csv.gz", dtype={"date": str})
    s = s[(s["min_calls"] == 10) & (s["flag_empty_day"] == 0)].copy()
    s["crowd"] = s["signal_unweighted"]
    s["trusted"] = s["signal_top"]
    s["untrusted"] = s["signal_bot"]
    s = s.sort_values(["ticker", "date"]).reset_index(drop=True)
    # attention: today's posts over this ticker's own trailing 20-day average.
    # Shifted so today's own volume is not inside its own baseline.
    base = s.groupby("ticker", sort=False)["post_count"].transform(
        lambda x: x.shift(1).rolling(20, min_periods=10).mean())
    s["attention"] = np.log1p(s["post_count"]) - np.log1p(base)

    d = s[["ticker", "date", "post_count", "crowd", "trusted", "untrusted",
           "attention"]].merge(px, on=["ticker", "date"], how="inner")
    return d[d["date"] >= cm.SPLIT].reset_index(drop=True)


SERIES = ["crowd", "trusted", "untrusted", "attention"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    d = build_panel()
    print(f"panel: {len(d):,} ticker-days, {d.ticker.nunique()} tickers, "
          f"{d.date.nunique():,} dates, {d.date.min()} to {d.date.max()}")

    print(f"\n{'=' * 92}")
    print("CROSS-GROUP CORRELATIONS  (Cookson report 0.088 to 0.166 "
          "between user groups)")
    print(f"{'=' * 92}")
    c = d[SERIES].corr()
    print(c.round(4).to_string())
    print("\n  Note: our groups are not their groups. Theirs are declared "
          "experience levels;\n  ours are computed trust tiers, which are cut "
          "from the same crowd and so are\n  far more correlated by "
          "construction. Not a like-for-like comparison.")

    rows = []
    for h in HORIZONS:
        tag = "  <-- Cookson's specification" if h == PAPER_HORIZON else "  (extension)"
        print(f"\n{'=' * 92}")
        print(f"UNIVARIATE, {h} day abnormal return{tag}")
        print(f"{'=' * 92}")
        print(f"  {'series':<14}{'bps per SD':>12}{'SE':>9}{'t':>8}"
              f"{'R2':>9}{'n':>9}   verdict")
        y_col = f"abn_{h}"
        sub = d[d[y_col].notna()].copy()
        for s in SERIES:
            m = sub[sub[s].notna()]
            z = (m[s] - m[s].mean()) / m[s].std()
            X = np.column_stack([np.ones(len(m)), z])
            b, se, t = ols_twoway(m[y_col].to_numpy(), X,
                                  m["ticker"], m["date"])
            r2 = r_squared(m[y_col].to_numpy(), X, b)
            v = "SIGNIFICANT" if abs(t[1]) > 1.96 else "not proven"
            print(f"  {s:<14}{b[1]*1e4:>+12.2f}{se[1]*1e4:>9.2f}{t[1]:>8.2f}"
                  f"{r2:>9.4f}{len(m):>9,}   {v}")
            rows.append(dict(spec="univariate", horizon=h, series=s,
                             bps=b[1] * 1e4, se_bps=se[1] * 1e4, t=t[1],
                             r2=r2, n=len(m)))

        print(f"\n  MULTIVARIATE, all four together (this is old item A10)")
        m = sub.dropna(subset=SERIES)
        Z = np.column_stack([np.ones(len(m))] +
                            [((m[s] - m[s].mean()) / m[s].std()).to_numpy()
                             for s in SERIES])
        b, se, t = ols_twoway(m[y_col].to_numpy(), Z, m["ticker"], m["date"])
        r2 = r_squared(m[y_col].to_numpy(), Z, b)
        print(f"  {'series':<14}{'bps per SD':>12}{'SE':>9}{'t':>8}")
        for i, s in enumerate(SERIES, start=1):
            v = "  SIGNIFICANT" if abs(t[i]) > 1.96 else ""
            print(f"  {s:<14}{b[i]*1e4:>+12.2f}{se[i]*1e4:>9.2f}{t[i]:>8.2f}{v}")
            rows.append(dict(spec="multivariate", horizon=h, series=s,
                             bps=b[i] * 1e4, se_bps=se[i] * 1e4, t=t[i],
                             r2=r2, n=len(m)))
        print(f"  R2 {r2:.4f}, n {len(m):,}   "
              f"(Cookson report R2 = 0.0321)")

    ART.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nCookson report: sentiment +5.8 bps (t = 4.83), "
          f"attention -14.3 bps (t = -2.75), R2 = 0.0321, next-day.")
    print(f"wrote {OUT}")


def self_test():
    """Planted data where the true coefficient is known and the errors are
    deliberately clustered.

    Naive OLS standard errors assume every row is independent. They are not:
    rows share a ticker and they share a date. With clustering planted in the
    errors, naive standard errors are far too small and will call a zero
    coefficient significant. The two-way estimator must widen them enough to
    stop that happening.
    """
    rng = np.random.default_rng(7)
    n_t, n_d = 38, 700
    tick = np.repeat([f"T{i:02d}" for i in range(n_t)], n_d)
    date = np.tile([f"d{j:04d}" for j in range(n_d)], n_t)
    # The REGRESSOR is clustered too, not just the errors. That is the
    # realistic case and the one where naive standard errors fail badly: a
    # sentiment signal is persistent within a ticker and moves together across
    # tickers on the same day. With an i.i.d. regressor the two-way correction
    # is nearly invisible (1.15x) and the test proves almost nothing.
    x = (np.repeat(rng.normal(0, 1.0, n_t), n_d)
         + np.tile(rng.normal(0, 1.0, n_d), n_t)
         + rng.normal(0, 0.6, n_t * n_d))

    # errors with BOTH a ticker component and a date component, and no
    # relationship to x at all: the true coefficient is exactly zero
    e_t = np.repeat(rng.normal(0, 1.0, n_t), n_d)
    e_d = np.tile(rng.normal(0, 1.0, n_d), n_t)
    y = e_t + e_d + rng.normal(0, 1.0, n_t * n_d)

    X = np.column_stack([np.ones(len(x)), x])
    b, se_2w, t_2w = ols_twoway(y, X, tick, date)
    # naive OLS standard errors
    resid = y - X @ b
    s2 = (resid ** 2).sum() / (len(y) - 2)
    se_ols = np.sqrt(np.diag(np.linalg.pinv(X.T @ X) * s2))

    print(f"   true coefficient is 0.0 by construction")
    print(f"   estimated            {b[1]:+.5f}")
    print(f"   naive OLS      SE {se_ols[1]:.5f}   t {b[1]/se_ols[1]:+.2f}")
    print(f"   two-way cluster SE {se_2w[1]:.5f}   t {t_2w[1]:+.2f}")
    print(f"   the clustered SE is {se_2w[1]/se_ols[1]:.2f}x wider")

    assert se_2w[1] > 3 * se_ols[1], \
        f"two-way clustering barely widened the standard error " \
        f"({se_2w[1]/se_ols[1]:.2f}x). With both the errors and the regressor " \
        f"clustered it should widen a great deal, and if it does not the " \
        f"estimator is not working"

    # A single draw cannot tell a working estimator from a broken one: even a
    # correct estimator rejects a true null sometimes. What matters is the
    # rejection RATE, so the null is simulated repeatedly and the false
    # positive rate is measured directly.
    print("\n   calibration: 80 simulations with a true coefficient of zero")
    rej_o = rej_c = 0
    ts = []
    for sd in range(80):
        r = np.random.default_rng(5000 + sd)
        xx = (np.repeat(r.normal(0, 1, n_t), n_d)
              + np.tile(r.normal(0, 1, n_d), n_t)
              + r.normal(0, 0.6, n_t * n_d))
        yy = (np.repeat(r.normal(0, 1, n_t), n_d)
              + np.tile(r.normal(0, 1, n_d), n_t)
              + r.normal(0, 1, n_t * n_d))
        XX = np.column_stack([np.ones(len(xx)), xx])
        bb, ss, tt = ols_twoway(yy, XX, tick, date)
        rr = yy - XX @ bb
        so = np.sqrt(np.diag(np.linalg.pinv(XX.T @ XX)
                             * (rr ** 2).sum() / (len(yy) - 2)))
        rej_o += abs(bb[1] / so[1]) > 1.96
        rej_c += abs(tt[1]) > 1.96
        ts.append(tt[1])
    ts = np.array(ts)
    print(f"     naive OLS  rejects {100*rej_o/80:5.1f}% of the time "
          f"(should be 5%)")
    print(f"     two-way    rejects {100*rej_c/80:5.1f}% of the time "
          f"(should be 5%)")
    print(f"     two-way t: sd {ts.std():.2f}, 95th pct of |t| "
          f"{np.percentile(np.abs(ts), 95):.2f}")
    assert rej_o / 80 > 0.4, \
        "the planted clustering was too weak for this test to mean anything"
    assert rej_c / 80 < 0.20, \
        f"two-way clustering still rejects a true null " \
        f"{100*rej_c/80:.0f}% of the time, so it is not controlling the " \
        f"false positive rate"
    assert ts.std() < 1.35, \
        "the two-way t statistic is not close to unit variance under the null"

    # And it must still FIND a real effect. Tested as an AVERAGE over seeds,
    # not on one draw: with a clustered regressor the coefficient's own
    # standard deviation across samples is about 0.068, so a single draw can
    # sit 0.2 away from the truth and prove nothing either way. An earlier
    # version asserted a single draw was within 0.05 of the planted value and
    # failed on a perfectly healthy estimator.
    bs, t2s = [], []
    for sd in range(30):
        r = np.random.default_rng(9000 + sd)
        xx = (np.repeat(r.normal(0, 1, n_t), n_d)
              + np.tile(r.normal(0, 1, n_d), n_t)
              + r.normal(0, 0.6, n_t * n_d))
        yy = (0.5 * xx + np.repeat(r.normal(0, 1, n_t), n_d)
              + np.tile(r.normal(0, 1, n_d), n_t)
              + r.normal(0, 1, n_t * n_d))
        XX = np.column_stack([np.ones(len(xx)), xx])
        bb, ss, tt = ols_twoway(yy, XX, tick, date)
        bs.append(bb[1]); t2s.append(tt[1])
    bs, t2s = np.array(bs), np.array(t2s)
    print(f"\n   with a real coefficient of 0.5 planted, 30 seeds:")
    print(f"     recovered mean {bs.mean():.4f} (sd across seeds {bs.std():.4f})")
    print(f"     clustered t: mean {t2s.mean():.2f}, "
          f"detected in {100*(np.abs(t2s) > 1.96).mean():.0f}% of seeds")
    assert abs(bs.mean() - 0.5) < 0.03, \
        f"the estimator is biased: recovered {bs.mean():.4f} against 0.5"
    assert (np.abs(t2s) > 1.96).mean() > 0.9, \
        "clustering destroyed a real effect in too many samples"

    print("\n   PASS: clustered errors are widened, a null stays a null,")
    print("   and a real effect is still detected")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
