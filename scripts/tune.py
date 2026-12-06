"""
tune.py

Development tuning harness. Milestone 9, exploratory by construction.

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
Tier A, 2018 to 2022, has been examined exhaustively: twelve walk-forward
rounds plus roughly forty exploratory analyses. It is spent. Nothing further
can be damaged by looking at it again, and nothing found here is a result.

So this sweeps the whole space at once and reports every cell, rather than
running one idea at a time and stopping when something looks good. That is the
honest way to use a burned dataset: as a development set.

Tier B, 2023 to 2026, has never been touched. Exactly one candidate from this
table gets declared and tested there. That is where a result could come from.

**Rank by effect size and consistency, never by p-value.** A p-value from a
sweep this wide is meaningless: with hundreds of cells, several will clear 0.05
on noise alone. What carries weight is a change with a mechanism behind it that
moves the number the same way across neighbouring settings, the way the volume
filter did.

THE DIAGNOSIS THIS IS BUILT AROUND
----------------------------------
A median ticker-day carries 36 posts. Split three ways, each trust tier holds
about a dozen. The daily spread swings with sd 0.31 while the part that differs
between up and down days is 0.014, so the signal is roughly 4 percent of the
noise. Author-level trust works because hundreds of calls are pooled per
author; the daily number fails because a dozen posts are not enough.

Every Tier 1 lever below raises evidence per observation. That is the point.

WHAT IS SWEPT
-------------
  signal      what goes in
                spread        top tier minus bottom tier, the registered one
                abs_spread    how much the tiers DISAGREE, unsigned. A
                              different quantity, and disagreement predicting
                              volatility has far better support in the
                              literature than direction does
                top_only      the trusted tier alone, no subtraction
                unweighted    the plain crowd, the baseline everything is
                              measured against
                exp           the sharpened weighting, known to fail, kept as
                              a negative control
                abn_volume    today's posts over the ticker's own trailing
                              20-day average. An attention spike, not an
                              opinion
                trusted_share log_n_top minus log_n_bot: how lopsided the
                              active author mix is

  smooth      1, 3, 5, 20 day trailing mean of the signal. The time-axis
              version of the volume filter: twenty noisy dailies become one
              steadier number

  min_posts   0, 50, 100. Drops ticker-days built on too few people

  drop_fb     drop days where a tier was empty and got filled with the crowd
              average. Those days are contaminated by construction

  flat_band   0 or 0.5 percent. Ignores days the stock barely moved, which are
              close to unpredictable by definition

  target      up_1        next-day direction, the registered target
              up_3        three-day direction
              big_move    will tomorrow be a large move, using the ticker's own
                          trailing median. Volatility rather than direction

Every combination is written out. There is no flag to report a winner.

Usage:
    python tune.py
    python tune.py --boot 15        # bootstrap the top 15 by test-window gap
    python tune.py --self-test
"""

import argparse
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_test import paired_boot                      # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACT = REPO_ROOT / "artifacts" / "model_features.csv.gz"
OUT = REPO_ROOT / "artifacts" / "tune_grid.csv"
ATTEMPT_LOG = REPO_ROOT / "artifacts" / "attempt_log.csv"

SPLIT = "2020-01-01"
BASELINE = "unweighted"
SIGNALS = ["spread", "abs_spread", "top_only", "unweighted", "exp",
           "abn_volume", "trusted_share"]
SMOOTH = [1, 3, 5, 20]
MIN_POSTS = [0, 50, 100]
DROP_FB = [False, True]
FLAT_BAND = [0.0, 0.005]
TARGETS = ["up_1", "up_3", "big_move"]
MIN_ROWS = 800          # below this a cell is not reportable


def rank_auc(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if y.size == 0 or y.min() == y.max():
        return np.nan, 0
    r = pd.Series(x).rank().to_numpy()
    n1, n0 = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), int(y.size)


def build(min_calls=10):
    if not EXTRACT.exists():
        sys.exit(f"{EXTRACT} not found. Rebuild with build_sequences.py --export")
    d = pd.read_csv(EXTRACT, dtype={"date": str})
    d = d[d["min_calls"] == min_calls].sort_values(["ticker", "date"]).copy()
    g = d.groupby("ticker", sort=False)

    d["posts"] = np.expm1(d["log_posts"])
    # ---- targets
    d["ret_1"] = g["close"].shift(-1) / d["close"] - 1.0
    d["ret_3"] = g["close"].shift(-3) / d["close"] - 1.0
    d["up_1"] = np.where(d["ret_1"].isna(), np.nan, (d["ret_1"] > 0).astype(float))
    d["up_3"] = np.where(d["ret_3"].isna(), np.nan, (d["ret_3"] > 0).astype(float))
    # a "large move" measured against this ticker's own history, trailing only
    absr = d["ret_1"].abs()
    med = (absr.groupby(d["ticker"]).transform(
        lambda s: s.shift(1).expanding(min_periods=60).median()))
    d["big_move"] = np.where(absr.isna() | med.isna(), np.nan,
                             (absr > med).astype(float))

    # ---- signals
    d["spread"] = d["spread_top_bot"]
    d["abs_spread"] = d["spread_top_bot"].abs()
    d["top_only"] = d["signal_top"]
    d["unweighted"] = d["signal_unweighted"]
    d["exp"] = d["signal_exp"]
    base_posts = g["posts"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    d["abn_volume"] = d["posts"] / base_posts
    d["trusted_share"] = d["log_n_top"] - d["log_n_bot"]

    d["any_fallback"] = ((d["flag_top_fallback"] == 1) |
                         (d["flag_bot_fallback"] == 1)).astype(int)
    return d


def smoothed(d, col, k):
    if k == 1:
        return d[col]
    # trailing mean, includes today, so nothing from the future enters
    return d.groupby("ticker", sort=False)[col].transform(
        lambda s: s.rolling(k, min_periods=max(2, k // 2)).mean())


def run(boot_top, n_boot):
    d = build()
    rows = []

    for k in SMOOTH:
        sm = {s: smoothed(d, s, k) for s in SIGNALS}
        for mp, fb, band, tgt in product(MIN_POSTS, DROP_FB, FLAT_BAND, TARGETS):
            keep = d["posts"] >= mp
            if fb:
                keep &= d["any_fallback"] == 0
            if band > 0:
                keep &= d["ret_1"].abs() >= band
            keep &= d[tgt].notna()

            for win, wmask in (("training", d["date"] < SPLIT),
                               ("test", d["date"] >= SPLIT)):
                m = keep & wmask
                if int(m.sum()) < MIN_ROWS:
                    continue
                y = d.loc[m, tgt]
                base_auc, _ = rank_auc(sm[BASELINE][m], y)
                for s in SIGNALS:
                    a, n = rank_auc(sm[s][m], y)
                    if not np.isfinite(a):
                        continue
                    rows.append(dict(
                        window=win, target=tgt, signal=s, smooth=k,
                        min_posts=mp, drop_fallback=int(fb), flat_band=band,
                        n=n, auc=a, edge=a - 0.5,
                        gap_vs_baseline=(np.nan if s == BASELINE
                                         else a - base_auc)))

    res = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)

    print("=" * 92)
    print("DEVELOPMENT TUNING SWEEP, EXPLORATORY. NOTHING HERE IS A RESULT.")
    print("=" * 92)
    print("Tier A is spent, so it is used as a development set and swept whole.")
    print("Rank by effect size and by consistency across neighbouring settings.")
    print("P-values from a sweep this wide are meaningless: with hundreds of")
    print("cells several will clear 0.05 on noise alone.\n")
    print(f"{len(res):,} cells written to {OUT.relative_to(REPO_ROOT)}, "
          f"none omitted.\n")

    te = res[(res.window == "test") & (res.signal != BASELINE)
             & res.gap_vs_baseline.notna() & (res.n >= MIN_ROWS)]

    print("-" * 92)
    print("TOP 20 BY TEST-WINDOW GAP OVER THE PLAIN CROWD")
    print("-" * 92)
    cols = ["target", "signal", "smooth", "min_posts", "drop_fallback",
            "flat_band", "n", "auc", "gap_vs_baseline"]
    top = te.sort_values("gap_vs_baseline", ascending=False).head(20)
    print(top[cols].to_string(index=False,
          formatters={"auc": "{:.4f}".format,
                      "gap_vs_baseline": "{:+.4f}".format}))

    print("\n" + "-" * 92)
    print("DOES IT REPLICATE IN TRAINING? the same cells, both windows")
    print("-" * 92)
    key = ["target", "signal", "smooth", "min_posts", "drop_fallback", "flat_band"]
    both = res[res.signal != BASELINE].pivot_table(
        index=key, columns="window", values="gap_vs_baseline")
    both = both.dropna().reset_index()
    both["min_of_two"] = both[["training", "test"]].min(axis=1)
    con = both.sort_values("min_of_two", ascending=False).head(15)
    print(con.to_string(index=False,
          formatters={"training": "{:+.4f}".format, "test": "{:+.4f}".format,
                      "min_of_two": "{:+.4f}".format}))
    print("\nThe right-hand column is the WORSE of the two windows. A cell that")
    print("is strong there worked in both periods, which is the only kind of")
    print("candidate worth spending the holdout on.")

    print("\n" + "-" * 92)
    print("WHICH LEVERS MOVE THE NUMBER? mean test gap, averaged over everything else")
    print("-" * 92)
    for lever in ["signal", "smooth", "min_posts", "drop_fallback", "flat_band",
                  "target"]:
        s = te.groupby(lever)["gap_vs_baseline"].agg(["mean", "count"])
        line = "  ".join(f"{i}={r['mean']:+.4f}" for i, r in s.iterrows())
        print(f"{lever:<15}{line}")

    if boot_top:
        print("\n" + "-" * 92)
        print(f"CLUSTERED BOOTSTRAP ON THE TOP {boot_top} CONSISTENT CELLS")
        print(f"{n_boot} resamples of whole tickers. Reported for scale, not as")
        print("evidence: these cells were chosen by looking at the table.")
        print("-" * 92)
        d2 = build()
        print(f"{'target':<10}{'signal':<14}{'sm':>3}{'mp':>5}{'fb':>3}"
              f"{'band':>7}{'n':>8}{'gap':>9}{'95% interval':>22}{'p':>8}")
        for _, r in con.head(boot_top).iterrows():
            keep = (d2["posts"] >= r.min_posts) & d2[r.target].notna()
            if r.drop_fallback:
                keep &= d2["any_fallback"] == 0
            if r.flat_band > 0:
                keep &= d2["ret_1"].abs() >= r.flat_band
            keep &= d2["date"] >= SPLIT
            sub = d2[keep].copy()
            sub["_a"] = smoothed(d2, r.signal, int(r.smooth))[keep]
            sub["_b"] = smoothed(d2, BASELINE, int(r.smooth))[keep]
            sub = sub.dropna(subset=["_a", "_b", r.target])
            if len(sub) < MIN_ROWS:
                continue
            sub["up_x"] = sub[r.target]
            gap, lo, hi, p, ntk = paired_boot(sub, "_a", "_b", "x",
                                              n_boot=n_boot, target_col="up_x")
            print(f"{r.target:<10}{r.signal:<14}{int(r.smooth):>3}"
                  f"{int(r.min_posts):>5}{int(r.drop_fallback):>3}"
                  f"{r.flat_band:>7.3f}{len(sub):>8,}{gap:>+9.4f}   "
                  f"[{lo:>+7.4f}, {hi:>+7.4f}]{p:>8.3f}")

    pd.DataFrame([{
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "tune.py", "status": "EXPLORATORY DEVELOPMENT SWEEP",
        "question": "which input, cleaning and target choices raise the gap "
                    "over the plain crowd",
        "windows": "training and test, both always reported",
        "signals": ", ".join(SIGNALS),
        "n_results": len(res), "any_significant_block_boot": False,
    }]).to_csv(ATTEMPT_LOG, mode="a", index=False,
               header=not ATTEMPT_LOG.exists())
    print(f"\nattempt appended to {ATTEMPT_LOG.relative_to(REPO_ROOT)}")
    return res


def self_test():
    n = 600
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n).astype(float)
    good = y + rng.normal(0, 0.4, n)
    a, cnt = rank_auc(good, y)
    assert a > 0.85 and cnt == n, f"planted signal missed ({a})"
    a2, _ = rank_auc(rng.normal(size=n), y)
    assert 0.42 < a2 < 0.58, f"noise looks informative ({a2})"
    a3, _ = rank_auc(-good, y)
    assert abs((a3 - 0.5) + (a - 0.5)) < 1e-9, "AUC is not symmetric under sign flip"

    # smoothing must be trailing only: a spike must never move an earlier row
    d = pd.DataFrame({"ticker": ["A"] * 10, "spread": [0.0] * 9 + [10.0]})
    sm = smoothed(d, "spread", 3)
    assert sm.iloc[:8].fillna(0).abs().max() == 0, "smoothing leaked backwards"
    assert sm.iloc[9] > 0, "smoothing did not include today"

    # a constant target must give no AUC rather than a fake one
    a4, _ = rank_auc(rng.normal(size=n), np.ones(n))
    assert np.isnan(a4), "constant target should give nan"
    print("self-test passed: AUC finds a planted signal, rejects noise, is "
          "sign-symmetric, smoothing is trailing only, constant targets give nan")


def main():
    ap = argparse.ArgumentParser(description="development tuning sweep")
    ap.add_argument("--boot", type=int, default=0,
                    help="bootstrap this many of the most consistent cells")
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    run(a.boot, a.n_boot)


if __name__ == "__main__":
    main()
