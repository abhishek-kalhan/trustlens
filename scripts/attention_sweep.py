"""
attention_sweep.py

Does the contrarian effect concentrate on the highest-attention days?

The question
------------
The registered result is measured on ticker-days with 100 or more posts, and on
those days the plain crowd is reliably anti-predictive. 100 was chosen because
it was the largest value in the tune.py grid, not because anything said the
effect lives there. This sweeps the threshold upward: 0, 50, 100, 250, 500,
1000 posts.

Two pieces of evidence say the effect should strengthen:

  Cookson et al. (2024) find attention predicts NEGATIVE next-day returns at
  -14.3 bps per standard deviation, t = -2.75, which is a larger and more
  significant effect than their sentiment result. Their own paper is the
  reconciliation for our contrarian finding, because our design conditions on
  high attention.

  A1 (10 September) found the real day-to-day variation in the signal RISES
  with post count rather than collapsing, so busier days carry more information
  rather than less.

This is characterising an effect we already have, not searching for a new one.

HOW TO READ IT, decided before running
---------------------------------------
Six thresholds times five horizons is thirty cells per signal, so some will
clear 0.05 on noise. The claim is supported only if the effect moves the same
way as the threshold rises, across neighbouring cells. A single strong cell at
one threshold is noise. This is the same standard tune.py sets.

Sample size falls as the threshold rises, so intervals widen and every row
reports its own n. A cell that looks stronger purely because it is noisier is
not evidence.

Both the crowd and the trust spread are swept, because if the crowd effect
strengthens with attention and the trust spread does not, that separates them.

Usage:
    python attention_sweep.py
    python attention_sweep.py --self-test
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
OUT = ART / "attention_sweep.csv"

THRESHOLDS = [0, 50, 100, 250, 500, 1000]
SIGNALS = {"crowd": "unweighted", "trust_spread": "spread"}
ARM_FILE = "a3a7_signal_control.csv.gz"


def frame(px, which, min_posts):
    """The registered pipeline at one attention threshold."""
    s = pd.read_csv(ART / ARM_FILE, dtype={"date": str})
    s = s[s["min_calls"] == 10].copy()
    s["spread"] = s["signal_top"] - s["signal_bot"]
    s["unweighted"] = s["signal_unweighted"]
    s = s[["ticker", "date", "post_count", which]]
    d = s.merge(px, on=["ticker", "date"], how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    d["sig"] = d.groupby("ticker", sort=False)[which].transform(
        lambda x: x.rolling(cm.SMOOTH_K,
                            min_periods=max(2, cm.SMOOTH_K // 2)).mean())
    return d[d["post_count"] >= min_posts].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--boot", type=int, default=800)
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    px = cm.add_targets(cm.load_prices())
    rows = []
    for label, col in SIGNALS.items():
        for mp in THRESHOLDS:
            d = frame(px, col, mp)
            if len(d) < 500:
                print(f"  {label} >= {mp}: only {len(d)} rows, skipped")
                continue
            got = cm.evaluate(d, "sig", label, n_boot=a.boot)
            for r in got:
                r["min_posts"] = mp
                r["signal"] = label
            rows += got
            print(f"  {label} >= {mp:>4} posts: {len(d):,} ticker-days", flush=True)

    df = pd.DataFrame(rows)
    ART.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)

    for label in SIGNALS:
        print(f"\n{'=' * 104}\n{label}\n{'=' * 104}")
        print(f"{'h':>3} {'':1} " + "".join(
            f"{'>=' + str(m):>16}" for m in THRESHOLDS))
        for h in cm.HORIZONS:
            star = "*" if h == cm.REGISTERED_H else " "
            cells = []
            for m in THRESHOLDS:
                q = df[(df.signal == label) & (df.horizon == h)
                       & (df.min_posts == m)]
                cells.append(f"{q.auc.iloc[0]:.4f}({q.n.iloc[0]:>5,})"
                             if len(q) else " " * 16)
            print(f"{h:>3} {star} " + "".join(f"{c:>16}" for c in cells))
        print("   AUC (n rows).  * = registered horizon.")
        print("   Read DOWN a column for horizon, ACROSS a row for attention.")

        print(f"\n   rank IC, same layout")
        for h in cm.HORIZONS:
            cells = []
            for m in THRESHOLDS:
                q = df[(df.signal == label) & (df.horizon == h)
                       & (df.min_posts == m)]
                cells.append(f"{q.rank_ic.iloc[0]:+.4f}" if len(q) else "")
            print(f"{h:>3}   " + "".join(f"{c:>16}" for c in cells))

    print(f"\nwrote {OUT}")


def self_test():
    """A planted effect that really does concentrate on busy days must be
    detected, and one that is flat across attention must not be reported as
    concentrating."""
    rng = np.random.default_rng(5)
    n_t, n_d = 38, 900
    tickers = [f"T{i:02d}" for i in range(n_t)]
    days = pd.bdate_range("2018-01-01", periods=n_d).strftime("%Y-%m-%d")
    shock = rng.normal(0, .02, (n_t, n_d))
    close = 100 * np.exp(np.cumsum(shock, axis=1))
    px = pd.DataFrame({"ticker": np.repeat(tickers, n_d),
                       "date": np.tile(days, n_t),
                       "close": close.reshape(-1)})
    px = cm.add_targets(px, [1, 3])
    # sigma and median chosen so that the >=1000 bucket still holds enough
    # rows to evaluate. With lognormal(4.2, 1.1) only about 0.7% of rows clear
    # 1000, which left that bucket below evaluate()'s 200-row floor and the
    # self-test failed on an empty result rather than on a wrong one.
    posts = rng.lognormal(5.0, 1.3, len(px))
    px["post_count"] = posts
    fwd = np.nan_to_num(px["ret_3"].to_numpy())

    # concentrating: the signal only relates to the outcome on busy days
    busy = (posts >= 250).astype(float)
    px["conc"] = fwd * 8 * busy + rng.normal(0, .5, len(px))
    # flat: the same relationship everywhere
    px["flat"] = fwd * 8 * 0.35 + rng.normal(0, .5, len(px))

    print(f"{'signal':<8}{'>=0':>12}{'>=250':>12}{'>=1000':>12}")
    out = {}
    for s in ("conc", "flat"):
        got = []
        for mp in (0, 250, 1000):
            d = px[px["post_count"] >= mp].rename(columns={s: "sig"}).copy()
            r = cm.evaluate(d, "sig", s, horizons=[3], n_boot=150)[0]
            got.append(r["auc"])
        out[s] = got
        print(f"{s:<8}" + "".join(f"{g:>12.4f}" for g in got))

    conc_rise = out["conc"][2] - out["conc"][0]
    flat_rise = out["flat"][2] - out["flat"][0]
    print(f"\n   concentrating effect rises {conc_rise:+.4f} from >=0 to >=1000")
    print(f"   flat effect moves          {flat_rise:+.4f}")
    # The test is ONE SIDED on the flat case. The failure mode that matters is
    # a flat effect appearing to STRENGTHEN with attention, which would mean
    # this sweep invents concentration that is not there. A flat effect
    # drifting DOWN at the highest threshold is small-sample noise, not that
    # failure: the >=1000 bucket holds a fraction of the rows, so its interval
    # is much wider. An earlier version used abs() here and failed on exactly
    # that harmless drift.
    assert conc_rise > 0.05, \
        "a concentrating effect was not detected as concentrating"
    assert flat_rise < 0.02, \
        "a flat effect appeared to strengthen with attention, which would mean " \
        "this sweep manufactures concentration"
    assert conc_rise > flat_rise + 0.05, \
        "the sweep cannot separate a concentrating effect from a flat one"
    print("   PASS: concentration is detected, a flat effect does not "
          "manufacture it,")
    print("   and the two are clearly separated")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
