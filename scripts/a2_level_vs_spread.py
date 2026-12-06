"""
a2_level_vs_spread.py

A2: use the trusted group's level, not the spread. (advisor redirect, work list A)

The claim being tested
----------------------
From the work plan: "Every paper that reports a working result uses a level. We
are the odd one out. Subtracting the worst group removes whatever the two groups
share, and if the shared part carries the information, we have been deleting the
signal and keeping the noise."

That is a testable statement with three parts, and this script tests all three
rather than only the first:

    1. Does the trusted tier's level, on its own, beat the plain crowd?
    2. Is the level predictive against 0.500 out of sample, on its own?
    3. What IS the shared part that the subtraction removes, and does removing
       it help or hurt?

Part 3 is the one the work plan assumes an answer to. The argument for A2 only
works if the shared component is informative. It might instead be the crowd
level, which this project has already measured as reliably anti-predictive
(AUC 0.4765, p < 0.001). If so, subtracting it is not deleting signal, it is
removing a known bias, and A2's premise is inverted.

What is already on record
--------------------------
`artifacts/tune_grid.csv` already sweeps `top_only` (the level) and reports the
point estimates. At the registered cell it scores 0.4882 on the test window.
This script is not discovering that number. What is missing from the sweep, and
what the advisor's reporting standard requires, is the level's own AUC against
0.500 with a clustered bootstrap interval, a p value, coverage, and both
windows reported separately. A sweep cell without an interval cannot support a
claim in either direction.

Method
------
Signals and windows come from tune.build() and tune.smoothed() by import, not
by reimplementation, so the control arm cannot silently diverge from the
registered path. Registered cell: 20-day trailing mean, min_posts 100, three
day horizon, no flat band, fallback days kept.

The control arm is checked against its recorded number before any treatment arm
is believed, as standing practice in this repository.

Intervals are clustered bootstraps resampling whole tickers, 2,000 times,
matching h2_test.py. Tickers are the independent unit; days within a ticker are
correlated.

The residual test (part 3)
---------------------------
signal_top is decomposed against the crowd:

    top = a + b * crowd + residual

fitted by least squares on the TRAINING window only, then applied to both
windows. b says how much of the trusted tier's level is simply the crowd. The
residual is what the trusted tier says that the crowd does not, which is the
quantity A2 is really asking about. Its AUC is reported the same way as
everything else.

Writes artifacts/a2_level_vs_spread.csv. Reads only.

Usage:
    python a2_level_vs_spread.py
    python a2_level_vs_spread.py --self-test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune                                              # noqa: E402
from tune import rank_auc, smoothed, SPLIT               # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "artifacts" / "a2_level_vs_spread.csv"
GRID = REPO_ROOT / "artifacts" / "tune_grid.csv"

# the registered cell
SMOOTH_K = 20
MIN_POSTS = 100
TARGETS = ["up_3", "up_1"]      # up_3 is registered, up_1 reported alongside
N_BOOT = 2000
SEED = 20260910

# control arm, as recorded in the project docs and in tune_grid.csv
CONTROL_RECORDED = 0.5224
CONTROL_TOL = 0.002

ARMS = [
    ("spread",     "trust spread, top minus bottom  (CONTROL)"),
    ("top_only",   "trusted tier level, no subtraction  (A2)"),
    ("unweighted", "plain crowd level  (baseline)"),
]


def auc_only(x, y):
    a, _ = rank_auc(x, y)
    return a


def cluster_boot_auc(df, col, tgt, n_boot=N_BOOT, seed=SEED):
    """AUC of one column with a clustered bootstrap interval, and a p value
    against 0.500. Whole tickers are resampled, matching h2_test.paired_boot."""
    groups = [g for _, g in df.groupby("ticker", sort=True)
              if g[tgt].notna().sum() > 30]
    if len(groups) < 3:
        return dict(auc=np.nan, lo=np.nan, hi=np.nan, p=np.nan, k=len(groups))
    rng = np.random.default_rng(seed)
    k = len(groups)

    def auc_of(sample):
        x = np.concatenate([g[col].to_numpy() for g in sample])
        y = np.concatenate([g[tgt].to_numpy() for g in sample])
        return auc_only(x, y)

    point = auc_of(groups)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        draws[i] = auc_of([groups[j] for j in rng.integers(0, k, k)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    p = 2 * min(np.nanmean(draws <= 0.5), np.nanmean(draws >= 0.5))
    return dict(auc=point, lo=lo, hi=hi, p=min(p, 1.0), k=k)


def cluster_boot_gap(df, a, b, tgt, n_boot=N_BOOT, seed=SEED):
    """Paired difference in AUC between two columns, same resampling."""
    groups = [g for _, g in df.groupby("ticker", sort=True)
              if g[tgt].notna().sum() > 30]
    rng = np.random.default_rng(seed)
    k = len(groups)

    def gap_of(sample):
        y = np.concatenate([g[tgt].to_numpy() for g in sample])
        xa = np.concatenate([g[a].to_numpy() for g in sample])
        xb = np.concatenate([g[b].to_numpy() for g in sample])
        return auc_only(xa, y) - auc_only(xb, y)

    point = gap_of(groups)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        draws[i] = gap_of([groups[j] for j in rng.integers(0, k, k)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    p = 2 * min(np.nanmean(draws <= 0), np.nanmean(draws >= 0))
    return dict(gap=point, lo=lo, hi=hi, p=min(p, 1.0), k=k)


def prepare():
    """The registered slice, with the smoothed signals attached."""
    d = tune.build()
    for s in ("spread", "top_only", "unweighted"):
        d[f"sm_{s}"] = smoothed(d, s, SMOOTH_K)
    d = d[d["posts"] >= MIN_POSTS].copy()
    return d


def residualise(d, train_mask):
    """top = a + b*crowd + residual, fitted on the training window only.

    Fitting on training only matters: the residual is then a transformation
    chosen without reference to the test window, so its test AUC is honest."""
    tr = d.loc[train_mask & d["sm_top_only"].notna() & d["sm_unweighted"].notna()]
    x = tr["sm_unweighted"].to_numpy(float)
    y = tr["sm_top_only"].to_numpy(float)
    b, a = np.polyfit(x, y, 1)
    d["sm_top_resid"] = d["sm_top_only"] - (a + b * d["sm_unweighted"])
    return d, a, b


def check_control(d, tgt="up_3"):
    """The control arm must reproduce its recorded number before anything else
    in this script is believed. Standing practice in this repository."""
    m = (d["date"] >= SPLIT) & d[tgt].notna()
    got = auc_only(d.loc[m, "sm_spread"], d.loc[m, tgt])
    delta = abs(got - CONTROL_RECORDED)
    status = "OK" if delta <= CONTROL_TOL else "FAILED"
    print(f"control arm: trust spread, test window, {tgt}  ->  {got:.4f}  "
          f"(recorded {CONTROL_RECORDED:.4f}, delta {delta:+.4f})  {status}")
    if delta > CONTROL_TOL:
        sys.exit("control arm did not reproduce. Nothing below is trustworthy.")
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    d = prepare()
    train_mask = d["date"] < SPLIT
    print(f"registered slice: {len(d):,} ticker-days, "
          f"{d['ticker'].nunique()} tickers, "
          f"smooth={SMOOTH_K}, min_posts={MIN_POSTS}")
    print(f"  training {int(train_mask.sum()):,} rows, "
          f"test {int((~train_mask).sum()):,} rows")
    print(f"  mean scored_share {d['scored_share'].mean():.3f}\n")

    check_control(d)

    d, ia, ib = residualise(d, train_mask)
    r = np.corrcoef(d.loc[d["sm_top_only"].notna() & d["sm_unweighted"].notna(),
                          ["sm_top_only", "sm_unweighted"]].T.to_numpy())[0, 1]
    print(f"\ntrusted level regressed on crowd level (fitted on training only):")
    print(f"  top = {ia:+.4f} + {ib:.4f} * crowd     correlation r = {r:.4f}")
    print(f"  {100*r**2:.1f}% of the trusted tier's level is the crowd's level\n")

    rows = []
    for tgt in TARGETS:
        print("=" * 86)
        print(f"TARGET {tgt}" + ("   (registered)" if tgt == "up_3" else ""))
        print("=" * 86)
        for win, wmask in (("training", train_mask), ("test", ~train_mask)):
            sub = d.loc[wmask & d[tgt].notna()].copy()
            print(f"\n  {win} window, {len(sub):,} rows, "
                  f"{sub['ticker'].nunique()} tickers")
            print(f"  {'signal':<44}{'AUC':>8}{'95% interval':>21}"
                  f"{'p vs .500':>11}   verdict")
            for col, label in ARMS + [("top_resid",
                                       "trusted level minus its crowd part")]:
                res = cluster_boot_auc(sub, f"sm_{col}", tgt, n_boot=a.boot)
                sig = not (res["lo"] <= 0.5 <= res["hi"])
                verdict = ("predictive" if sig and res["auc"] > .5
                           else "ANTI-predictive" if sig
                           else "chance")
                print(f"  {label:<44}{res['auc']:>8.4f}"
                      f"   [{res['lo']:.4f}, {res['hi']:.4f}]"
                      f"{res['p']:>11.3f}   {verdict}")
                rows.append(dict(target=tgt, window=win, kind="own_auc",
                                 signal=col, label=label, n=len(sub), **res))

            print(f"\n  {'paired comparison':<44}{'gap':>8}{'95% interval':>21}"
                  f"{'p vs 0':>11}   verdict")
            for aa, bb, lab in [
                    ("top_only", "unweighted", "level  vs  crowd"),
                    ("spread", "top_only",     "spread vs  level"),
                    ("spread", "unweighted",   "spread vs  crowd")]:
                g = cluster_boot_gap(sub, f"sm_{aa}", f"sm_{bb}", tgt,
                                     n_boot=a.boot)
                v = "not proven" if g["lo"] <= 0 <= g["hi"] else "SIGNIFICANT"
                print(f"  {lab:<44}{g['gap']:>+8.4f}"
                      f"   [{g['lo']:+.4f}, {g['hi']:+.4f}]"
                      f"{g['p']:>11.3f}   {v}")
                rows.append(dict(target=tgt, window=win, kind="gap",
                                 signal=f"{aa}_vs_{bb}", label=lab,
                                 n=len(sub), **g))
        print()

    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


def self_test():
    """Synthetic data with known answers, no database.

    1. A signal built to be predictive must come back significant, and a pure
       noise signal must not. That checks the interval is not simply always
       narrow or always wide.
    2. The residual test must recover a trusted-specific component that is
       predictive even when the crowd component it is mixed with is not.
    """
    rng = np.random.default_rng(7)
    n_tk, n_day = 30, 400
    tk = np.repeat([f"T{i}" for i in range(n_tk)], n_day)

    # a latent "truth" per row, the crowd tracks it with the WRONG sign,
    # the trusted tier carries the crowd plus a correct-signed private part
    truth = rng.normal(size=n_tk * n_day)
    up = (truth > 0).astype(float)
    crowd = -0.8 * truth + rng.normal(0, .6, truth.size)
    private = 0.9 * truth + rng.normal(0, .6, truth.size)
    top = 0.7 * crowd + 0.5 * private
    noise = rng.normal(size=truth.size)

    d = pd.DataFrame(dict(ticker=tk, date=np.tile(np.arange(n_day), n_tk),
                          sm_unweighted=crowd, sm_top_only=top,
                          sm_noise=noise, up_3=up))
    d["date"] = d["date"].astype(str)

    print("1. does the interval separate a real signal from noise?")
    for col, expect in (("sm_unweighted", True), ("sm_noise", False)):
        r = cluster_boot_auc(d, col, "up_3", n_boot=400)
        sig = not (r["lo"] <= 0.5 <= r["hi"])
        print(f"   {col:<16} AUC {r['auc']:.4f}  "
              f"[{r['lo']:.4f}, {r['hi']:.4f}]  significant={sig}")
        assert sig == expect, f"{col}: expected significant={expect}"
    print("   PASS")

    print("\n2. does residualising recover the trusted-only component?")
    train = pd.Series(np.tile(np.arange(n_day) < n_day // 2, n_tk),
                      index=d.index)
    d2, ia, ib = residualise(d.copy(), train)
    raw = cluster_boot_auc(d2, "sm_top_only", "up_3", n_boot=400)
    res = cluster_boot_auc(d2, "sm_top_resid", "up_3", n_boot=400)
    print(f"   fitted b = {ib:.3f}")
    print(f"   trusted level        AUC {raw['auc']:.4f}")
    print(f"   trusted minus crowd  AUC {res['auc']:.4f}")
    # the private part is correct-signed, the crowd part is wrong-signed, so
    # removing the crowd must move the AUC further from 0.500 on the high side
    assert res["auc"] > raw["auc"] + 0.02, \
        f"residual did not recover the private component: {res['auc']:.4f} vs {raw['auc']:.4f}"
    print("   PASS: removing the crowd part exposes the trusted-only signal")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
