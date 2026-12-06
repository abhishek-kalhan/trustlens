"""
power_by_tickers.py

How many tickers would a future study need?

The question this answers
-------------------------
Milestone 8 reports that this design can only reliably detect an AUC gap of
about 0.014, and that a future study needs MORE TICKERS and not more days per
ticker. Both of those statements were arithmetic from a single interval. This
measures them instead.

The reason it is tickers and not days
--------------------------------------
The study has 27,787 ticker-days per arm, which sounds like a lot of
observations. Statistically it behaves like 38.

All 38 tickers move together when the market moves, so two tickers on the same
day are not independent. Days within one ticker are not independent either,
because a stock's behaviour carries over. The only unit that is close to
independent is a whole ticker's time series. So every bootstrap in
this project resamples whole tickers, and `h2_test.paired_boot` does the
same.

So adding YEARS to the same 38 tickers barely moves the interval. Adding
TICKERS moves it as 1/sqrt(k). This script measures that exponent instead of
assuming it.

Method
------
Subsample k of the 38 tickers at random, run the project's own clustered
bootstrap on that subset, record the width of the 95 percent interval, and
repeat. Average over many draws of which k tickers were picked, so the answer
does not depend on which ones happened to be chosen.

Then fit width = c / k**e and read off the ticker counts needed to detect
smaller effects.

A note on what this does and does not say
------------------------------------------
This measures PRECISION, which is how tightly the design can pin down a number.
It says nothing about whether a bigger study would find an effect. If the true
effect is zero, a 300 ticker study measures zero more precisely. The value of
the exercise is that it turns "we would need more tickers" into a number that
can be defended, and it tells a future researcher whether the study is worth
attempting at all.

Usage:
    python power_by_tickers.py --self-test
    python power_by_tickers.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_level_vs_spread import auc_only                          # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "power_by_tickers.csv"

SPLIT = "2020-01-01"
HORIZON = 20
SMOOTH_K = 20
N_BOOT = 600            # per subsample; 2,000 elsewhere, reduced for the sweep
N_REPEATS = 25          # random draws of WHICH k tickers
K_GRID = [6, 10, 14, 18, 22, 26, 30, 34, 38]
SEED = 17

# Milestone 8's recorded half width for the three day paired comparison, from
# the interval [-0.0162, +0.0108].
M8_HALF_WIDTH = 0.0135


def build():
    """The registered signal and a 20 day forward direction, test window."""
    mf = pd.read_csv(ART / "model_features.csv.gz", dtype={"date": str})
    mf = mf[mf["min_calls"] == 10][["ticker", "date", "close"]].copy()
    mf = mf.sort_values(["ticker", "date"]).reset_index(drop=True)
    fwd = mf.groupby("ticker", sort=False)["close"].shift(-HORIZON)
    ret = fwd / mf["close"] - 1.0
    mf["up"] = np.where(ret.isna(), np.nan, (ret > 0).astype(float))

    s = pd.read_csv(ART / "a3a7_signal_control.csv.gz", dtype={"date": str})
    s = s[(s["min_calls"] == 10) & (s["flag_empty_day"] == 0)].copy()
    s = s.sort_values(["ticker", "date"]).reset_index(drop=True)
    s["crowd"] = s.groupby("ticker", sort=False)["signal_unweighted"].transform(
        lambda x: x.rolling(SMOOTH_K, min_periods=max(2, SMOOTH_K // 2)).mean())

    d = s[["ticker", "date", "crowd"]].merge(mf[["ticker", "date", "up"]],
                                             on=["ticker", "date"], how="inner")
    return d[(d["date"] >= SPLIT) & d["up"].notna() &
             d["crowd"].notna()].reset_index(drop=True)


def boot_width(groups, rng, n_boot=N_BOOT):
    """Width of the 95 percent clustered bootstrap interval on this ticker set.

    Same resampling as a2_level_vs_spread.cluster_boot_auc: whole tickers, with
    replacement, as many draws as there are tickers.
    """
    k = len(groups)
    xs = [g["crowd"].to_numpy() for g in groups]
    ys = [g["up"].to_numpy() for g in groups]
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, k, k)
        draws[i] = auc_only(np.concatenate([xs[j] for j in idx]),
                            np.concatenate([ys[j] for j in idx]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return hi - lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    d = build()
    all_groups = [g for _, g in d.groupby("ticker", sort=True)
                  if g["up"].notna().sum() > 30]
    n_all = len(all_groups)
    print(f"panel: {len(d):,} ticker-days, {n_all} usable tickers, "
          f"{d.date.min()} to {d.date.max()}, {HORIZON} day horizon")
    print(f"resampling unit: the whole ticker, matching h2_test.paired_boot\n")

    rng = np.random.default_rng(SEED)
    rows = []
    print(f"  {'tickers':>8}{'mean 95% width':>17}{'half width':>13}"
          f"{'sd across draws':>18}")
    for k in K_GRID:
        if k > n_all:
            continue
        widths = []
        reps = 1 if k == n_all else N_REPEATS
        for _ in range(reps):
            pick = rng.choice(n_all, size=k, replace=False)
            widths.append(boot_width([all_groups[j] for j in pick], rng))
        w = float(np.mean(widths))
        sd = float(np.std(widths)) if len(widths) > 1 else 0.0
        print(f"  {k:>8}{w:>17.4f}{w/2:>13.4f}{sd:>18.4f}")
        rows.append(dict(tickers=k, width=w, half_width=w / 2, sd=sd,
                         repeats=reps))

    df = pd.DataFrame(rows)

    # fit width = c * k**(-e). A log-log line: log w = log c - e log k.
    e, logc = np.polyfit(np.log(df["tickers"]), np.log(df["width"]), 1)
    e = -e
    c = float(np.exp(logc))
    pred = c * df["tickers"] ** (-e)
    r2 = 1 - ((df["width"] - pred) ** 2).sum() / \
        ((df["width"] - df["width"].mean()) ** 2).sum()

    print(f"\n  fitted   width = {c:.4f} x tickers^-{e:.3f}   (R2 {r2:.4f})")
    print(f"  theory says the exponent is 0.500 if whole tickers are the "
          f"independent unit")
    print(f"  measured exponent {e:.3f}")

    print(f"\n{'=' * 72}")
    print("WHAT A FUTURE STUDY WOULD NEED")
    print(f"{'=' * 72}")
    print(f"  Milestone 8's recorded half width, 38 tickers: {M8_HALF_WIDTH:.4f}")
    here = float(df[df.tickers == n_all].half_width.iloc[0])
    print(f"  measured here on the 20 day crowd signal:      {here:.4f}")
    print("  (different arm and horizon, so these are close but not the same "
          "number)\n")

    # Two starting points, because they answer two different questions.
    #
    #   "single arm"  is what this script measured: the interval on ONE
    #                 signal's AUC, 20 day crowd.
    #   "M8 paired"   is the interval on the DIFFERENCE between two arms, which
    #                 is what H2 actually asks and what the write-up quotes.
    #                 Pairing cancels the variation both arms share, so it is
    #                 tighter to begin with.
    #
    # The fitted exponent is a property of the resampling and applies to both.
    print(f"  {'to detect a gap of':>20}{'from single arm':>18}"
          f"{'from M8 paired':>17}")
    for target in [0.0135, 0.010, 0.0075, 0.005, 0.0025]:
        need_single = n_all * (here / target) ** (1.0 / e)
        need_paired = n_all * (M8_HALF_WIDTH / target) ** (1.0 / e)
        need_paired = max(need_paired, float(n_all))
        star = "  <-- what we have" if abs(target - M8_HALF_WIDTH) < 1e-9 else ""
        print(f"  {target:>20.4f}{need_single:>18.0f}{need_paired:>17.0f}"
              f"{star}")
    print("\n  Read the right hand column. It starts from the interval the "
          "milestone\n  actually reports, so it is the one to quote.")

    print("\n  Adding YEARS to the same tickers does not appear in this table,")
    print("  because days inside a ticker are not independent. So")
    print("  Tier B, which is 8 tickers over 4 more years, cannot settle it.")

    ART.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


def self_test():
    """Two properties have to hold, and one of them is the whole argument.

    1. On data where every row IS independent, the interval must shrink as
       1/sqrt(n). This is the textbook rate, and it checks the bootstrap code.

    2. On data with a ticker level component, resampling WHOLE tickers must give
       a wider interval than resampling individual rows. If it did not, the
       clustering would be doing nothing and the entire power argument would be
       unfounded.
    """
    rng = np.random.default_rng(3)

    # ---- 1: independent rows, width should fall as 1/sqrt(n)
    print("   CASE 1, independent rows: does the interval shrink as 1/sqrt(n)?")
    widths = {}
    for n in [500, 2000, 8000]:
        x = rng.normal(size=n)
        y = (rng.random(n) < 0.5 + 0.08 * np.tanh(x)).astype(float)
        draws = np.empty(400)
        for i in range(400):
            idx = rng.integers(0, n, n)
            draws[i] = auc_only(x[idx], y[idx])
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        widths[n] = hi - lo
        print(f"     n {n:>6}   width {hi - lo:.4f}")
    ratio = widths[500] / widths[8000]
    print(f"     16x the rows narrowed it {ratio:.2f}x, theory says 4.00x")
    assert 3.0 < ratio < 5.2, \
        f"the interval did not shrink at the 1/sqrt(n) rate (got {ratio:.2f}x)"
    print("     PASS")

    # ---- 2: clustered data, ticker resampling must be wider than row resampling
    print("\n   CASE 2, clustered data: is ticker resampling wider than row "
          "resampling?")
    n_t, n_d = 30, 400
    frames = []
    for t in range(n_t):
        # a ticker level shift in the signal-outcome relationship, which is
        # exactly the structure that makes rows within a ticker dependent
        tilt = rng.normal(0, 0.25)
        x = rng.normal(size=n_d)
        y = (rng.random(n_d) < 0.5 + tilt * np.tanh(x)).astype(float)
        frames.append(pd.DataFrame(dict(ticker=f"T{t:02d}", crowd=x, up=y)))
    d = pd.concat(frames, ignore_index=True)
    groups = [g for _, g in d.groupby("ticker", sort=True)]

    w_ticker = boot_width(groups, np.random.default_rng(5), n_boot=500)

    x_all = d["crowd"].to_numpy()
    y_all = d["up"].to_numpy()
    n = len(d)
    r = np.random.default_rng(5)
    draws = np.empty(500)
    for i in range(500):
        idx = r.integers(0, n, n)
        draws[i] = auc_only(x_all[idx], y_all[idx])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    w_row = hi - lo

    print(f"     resampling whole tickers  width {w_ticker:.4f}")
    print(f"     resampling single rows    width {w_row:.4f}")
    print(f"     clustering is {w_ticker / w_row:.2f}x wider")
    assert w_ticker > w_row * 1.5, \
        "resampling whole tickers was not meaningfully wider than resampling " \
        "rows. If that were true, ticker count would not be the binding " \
        "constraint and the power argument would be wrong."
    print("     PASS: the ticker is the binding unit, which is the premise of "
          "this script")

    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
