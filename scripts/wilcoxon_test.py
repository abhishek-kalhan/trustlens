"""
wilcoxon_test.py

The registered statistical test for Milestone 9 (SCRUM-94).

What SCRUM-94 specifies, and what this runs
-------------------------------------------
    Single hypothesis: directional accuracy significantly above 50 percent
    chance across the 12 round walk-forward, and significantly higher than the
    unweighted equal-vote baseline.

    Primary test is a one-sided Wilcoxon signed-rank at alpha 0.05 with the
    null at 50 percent. Diebold-Mariano as a secondary check.

    Practical target is at least 55 percent mean per-round accuracy.

Unit of analysis follows SCRUM-93: pooled across tickers for the primary test,
giving 12 paired observations, with the per ticker figure reported as a
descriptive breakdown only. Per ticker would give 456 observations, but rounds
are serially correlated and tickers move together, so feeding 456 correlated
observations into a test that assumes independence produces p-values that look
better than they are.

The Wilcoxon p-values here are EXACT. With 12 rounds there are only 4,096 sign
assignments, so the null distribution is enumerated rather than approximated.
No normal approximation, and no scipy dependency.

A third comparison, added and flagged
-------------------------------------
The registered null of 50 percent is not the right bar for this data and it
would flatter any result reported against it.

Up days are 53 to 59 percent of the sample depending on the round. A model that
predicted "up" every single day would score about 55 percent accuracy, clear
the 50 percent null, and hit the 55 percent practical target, while having
learned nothing at all.

So the majority class baseline is computed per round and printed beside every
accuracy figure, and the test against it is run as well. It is marked NOT
REGISTERED because it is not in SCRUM-94. It is included because reporting a
number against the 50 percent null without it would be misleading, and the
registered comparison against the unweighted arm is unaffected either way.

Usage:
    python wilcoxon_test.py
    python wilcoxon_test.py --horizon 3
    python wilcoxon_test.py --self-test
"""

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import CUTOFFS, SPAN_END  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACT = REPO_ROOT / "artifacts" / "model_features.csv.gz"
OUT = REPO_ROOT / "artifacts" / "wilcoxon_test.csv"
PRED = {1: REPO_ROOT / "artifacts" / "predictions.csv",
        3: REPO_ROOT / "artifacts" / "predictions_h3.csv"}

ARMS = ["technical", "sentiment", "trust", "trust_technical"]
CONTRIBUTION, BASELINE = "trust", "sentiment"
PRACTICAL_TARGET = 0.55
ALPHA = 0.05


# ---------------------------------------------------------------- statistics
def signed_rank_stat(d):
    """W+, the sum of ranks of the positive differences. Zeros dropped, ties
    given average ranks, both standard."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return np.nan, 0
    r = pd.Series(np.abs(d)).rank().to_numpy()
    return float(r[d > 0].sum()), d.size


def wilcoxon_exact_greater(d):
    """One-sided exact Wilcoxon signed-rank: is the median difference > 0?

    Enumerates every sign assignment rather than approximating. With n <= 20
    that is at most a million combinations and it is exact, which matters at
    n = 12 where the normal approximation is poor.
    """
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    n = d.size
    if n == 0:
        return np.nan, np.nan, 0
    if n > 20:
        sys.exit(f"{n} observations is too many to enumerate exactly")
    w_obs = signed_rank_stat(d)[0]
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    hits = 0
    for signs in product([0, 1], repeat=n):
        if (ranks * np.array(signs)).sum() >= w_obs:
            hits += 1
    return w_obs, hits / (2 ** n), n


def diebold_mariano(loss_a, loss_b):
    """Secondary check, per SCRUM-94. Compares mean loss with a small sample
    correction. With 12 observations this is fragile and is reported as
    supporting evidence only, never as the verdict."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = d.size
    if n < 3 or d.std(ddof=1) == 0:
        return np.nan, np.nan
    dm = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    # Harvey, Leybourne and Newbold small sample correction
    dm *= np.sqrt((n + 1 - 2) / n) if n > 2 else 1.0
    return float(dm), int(n)


# ---------------------------------------------------------------- the data
def per_round(horizon):
    """Pooled directional accuracy per round per arm, plus the majority class
    baseline for that round."""
    path = PRED[horizon]
    if not path.exists():
        sys.exit(f"{path} not found. Produce it with train_lstm.py "
                 f"--dump-predictions.")
    d = pd.read_csv(path, dtype={"date": str})
    d["correct"] = ((d["prob"] >= 0.5).astype(int) == d["y_true"]).astype(int)

    acc = d.groupby(["cutoff", "arm"])["correct"].mean().unstack()
    # majority class share for the round, the accuracy of always guessing the
    # more common answer
    up = d[d["arm"] == ARMS[0]].groupby("cutoff")["y_true"].mean()
    acc["majority"] = np.maximum(up, 1 - up)
    acc["up_rate"] = up

    per_ticker = (d.groupby(["cutoff", "arm", "ticker"])["correct"].mean()
                  .groupby(["cutoff", "arm"]).mean().unstack())
    return acc, per_ticker


def coverage_per_round():
    """Scored author coverage per round. SCRUM-93 requires this reported
    alongside the results: coverage grows as authors accumulate history, so an
    accuracy trend could reflect that growth rather than the method."""
    if not EXTRACT.exists():
        return None
    df = pd.read_csv(EXTRACT, usecols=["ticker", "date", "min_calls",
                                       "scored_share"], dtype={"date": str})
    df = df[df["min_calls"] == 10]
    out = {}
    for c in CUTOFFS:
        w = df[(df["date"] >= c) & (df["date"] < SPAN_END[c])]
        out[c] = float(w["scored_share"].mean()) if len(w) else np.nan
    return pd.Series(out, name="coverage")


# ---------------------------------------------------------------- reporting
def verdict(p):
    if not np.isfinite(p):
        return "n/a"
    return "SIGNIFICANT" if p < ALPHA else "not proven"


def run(horizon):
    acc, per_ticker = per_round(horizon)
    cov = coverage_per_round()
    acc = acc.reindex(CUTOFFS)

    reg = " (REGISTERED PRIMARY)" if horizon == 1 else " (secondary target)"
    print("=" * 78)
    print(f"REGISTERED TEST, SCRUM-94{reg}   horizon {horizon} day")
    print("=" * 78)
    print("One-sided Wilcoxon signed-rank, alpha 0.05, exact p by enumeration.")
    print("Unit is the round, pooled across tickers, per SCRUM-93. 12 observations.\n")

    show = acc[ARMS + ["majority", "up_rate"]].copy()
    if cov is not None:
        show["coverage"] = cov.reindex(acc.index)
    print("Pooled directional accuracy per round\n")
    print((show * 100).round(1).to_string())

    print(f"\nMean per-round accuracy, against the {PRACTICAL_TARGET:.0%} "
          f"practical target from SCRUM-94:\n")
    for a in ARMS:
        m = acc[a].mean()
        flag = "meets target" if m >= PRACTICAL_TARGET else "below target"
        print(f"  {a:<18}{100*m:>6.2f}%   {flag}")
    print(f"  {'majority class':<18}{100*acc['majority'].mean():>6.2f}%   "
          f"<- what guessing the commoner answer every day would score")

    rows = []
    print(f"\n{'test':<52}{'W+':>7}{'p':>9}   verdict")

    # 1. registered: each arm against the 50 percent null
    for a in ARMS:
        w, p, n = wilcoxon_exact_greater(acc[a] - 0.50)
        rows.append(dict(horizon=horizon, test=f"{a} > 50%", registered=True,
                         w=w, p=p, n=n))
        print(f"{'REGISTERED  ' + a + ' > 50% chance':<52}{w:>7.1f}{p:>9.4f}   {verdict(p)}")

    # 2. registered: the contribution against the unweighted baseline
    w, p, n = wilcoxon_exact_greater(acc[CONTRIBUTION] - acc[BASELINE])
    rows.append(dict(horizon=horizon, test=f"{CONTRIBUTION} > {BASELINE}",
                     registered=True, w=w, p=p, n=n))
    print(f"{'REGISTERED  ' + CONTRIBUTION + ' > ' + BASELINE:<52}"
          f"{w:>7.1f}{p:>9.4f}   {verdict(p)}")

    # 3. not registered, and necessary
    print()
    for a in ARMS:
        w, p, n = wilcoxon_exact_greater(acc[a] - acc["majority"])
        rows.append(dict(horizon=horizon, test=f"{a} > majority class",
                         registered=False, w=w, p=p, n=n))
        print(f"{'not registered  ' + a + ' > majority class':<52}"
              f"{w:>7.1f}{p:>9.4f}   {verdict(p)}")

    # secondary
    dm, n = diebold_mariano(1 - acc[CONTRIBUTION], 1 - acc[BASELINE])
    print(f"\nDiebold-Mariano secondary, {CONTRIBUTION} against {BASELINE}: "
          f"DM = {dm:+.3f} on {n} rounds")
    print("With 12 observations this is fragile. Supporting evidence only.")

    print("\nPer ticker macro accuracy, descriptive breakdown only, not tested:")
    print((per_ticker.reindex(CUTOFFS)[ARMS] * 100).round(1).mean().round(2).to_string())

    if cov is not None:
        r = np.corrcoef(np.arange(len(acc)), cov.reindex(acc.index))[0, 1]
        print(f"\nCONFOUND, required by SCRUM-93: scored author coverage runs "
              f"{100*cov.min():.1f}% to {100*cov.max():.1f}% across rounds,")
        print(f"rising with round number at r = {r:+.2f}. Authors accumulate "
              f"history as the cutoff advances, so any")
        print("upward accuracy trend has to be read against this, not "
              "attributed to the method.")

    res = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, mode="a", index=False, header=not OUT.exists())
    print(f"\nall {len(res)} tests written to {OUT.relative_to(REPO_ROOT)}, "
          f"none omitted")
    return res


def self_test():
    # a clearly positive shift must be detected
    w, p, n = wilcoxon_exact_greater(np.array([0.02] * 10 + [-0.001, -0.002]))
    assert p < 0.01, f"clear positive shift missed (p={p})"
    # symmetric noise must not be
    w, p, n = wilcoxon_exact_greater(np.array([0.01, -0.01, 0.02, -0.02,
                                              0.03, -0.03, 0.005, -0.005]))
    assert p > 0.4, f"symmetric noise came out significant (p={p})"
    # all negative must be as far from significant as possible
    w, p, n = wilcoxon_exact_greater(np.array([-0.01] * 8))
    assert p > 0.99, f"all-negative differences not handled (p={p})"
    # exactness: n=4 all positive gives exactly 1/16
    w, p, n = wilcoxon_exact_greater(np.array([1.0, 2.0, 3.0, 4.0]))
    assert abs(p - 1 / 16) < 1e-12, f"exact enumeration wrong (p={p})"
    # zeros are dropped, not counted
    _, _, n = wilcoxon_exact_greater(np.array([0.0, 0.0, 1.0, 2.0]))
    assert n == 2, f"zeros not dropped ({n})"
    print("self-test passed: detects a real shift, rejects symmetric noise, "
          "handles all-negative, exact p matches 1/16 by hand, zeros dropped")


def main():
    ap = argparse.ArgumentParser(description="registered Wilcoxon test, SCRUM-94")
    ap.add_argument("--horizon", type=int, default=1, choices=sorted(PRED))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    run(a.horizon)


if __name__ == "__main__":
    main()
