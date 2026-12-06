"""
shrinkage_test.py

Does shrinking sparse authors' trust scores toward the base rate make the
trust ranking better? Pre-registered 7 September 2026, before this file existed.

The observation this comes from
-------------------------------
formula_deciles.csv, from Milestone 6, shows next-day call accuracy rising with
trust decile to decile 7 and then falling back. The top decile is not the most
accurate group. Decile 5 carries 50,610 calls and decile 9 carries 11,620, so
the extreme deciles hold the authors who post least. With min_calls = 10, an
author who went 9 for 10 scores 0.90 on a denominator of ten and lands at the
top on luck.

That is a small-sample problem. Bar-Haim's skill correction and the Peirce
skill score, both already tested in Milestone 6, correct for BIAS and do
nothing about sample size, which is why neither addressed it.

What is declared, and it is declared before the run
---------------------------------------------------
Two estimators, one run each. No third, no sweep over their parameters, no
change of decile count.

  raw       hits / calls, the current formula, as the comparison
  eb        empirical Bayes: (hits + m*p0) / (calls + m). p0 is the base rate
            over scored authors before that cutoff. m is estimated from the
            population by method of moments, not chosen to make the answer
            look good.
  wilson    Wilson lower bound at z = 1.96, fixed in advance.

Predicted, relative to raw:
  1. the top-minus-bottom decile gap widens
  2. the rank correlation between decile and accuracy rises above +0.839
  3. the top decile becomes the most accurate, or gets closer than decile 7

Support needs at least two of the three, for at least one estimator, with the
gap widening significantly under the same one-sided Wilcoxon used everywhere
else in this project. One of three is inconclusive, not support.

Everything is computed per cutoff from history strictly before it, then scored
on the next-day calls those authors make in the following quarter. Horizon is
next trading day throughout, the same horizon H2 uses.

Usage:
    python shrinkage_test.py
    python shrinkage_test.py --self-test
"""

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_formulas import CUTOFFS, load, DB_PATH   # noqa: E402
from wilcoxon_test import wilcoxon_exact_greater      # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "artifacts" / "shrinkage_test.csv"
ATTEMPT_LOG = REPO_ROOT / "artifacts" / "attempt_log.csv"

MIN_CALLS = 10          # unchanged from the registered configuration
N_DECILES = 10          # unchanged
WILSON_Z = 1.96         # declared in advance
ESTIMATORS = ["raw", "eb", "wilson"]
RAW_BASELINE_RHO = 0.839   # what raw scores, from the motivating table


# ------------------------------------------------------------- estimators
def moment_prior_strength(hits, calls, p0):
    """Method of moments prior strength m for a beta-binomial.

    m is how many pseudo-calls of evidence the population prior is worth. It
    comes from how much the observed hit rates vary beyond what binomial noise
    alone would produce. If the spread is entirely explainable as noise, m is
    large and everyone is pulled hard toward the base rate. If authors really
    do differ, m is small and the data speaks.

    Nothing here looks at next-quarter outcomes, so it cannot be tuned to the
    answer.
    """
    p = hits / calls
    obs_var = np.average((p - p0) ** 2, weights=calls)
    exp_noise = p0 * (1 - p0) * np.average(1.0 / calls, weights=calls)
    signal = obs_var - exp_noise
    if signal <= 0:
        return float("inf")          # all spread is noise, shrink everything
    return float(p0 * (1 - p0) / signal)


def score(kind, hits, calls, p0, m):
    if kind == "raw":
        return hits / calls
    if kind == "eb":
        if not np.isfinite(m):
            return np.full(len(hits), p0)
        return (hits + m * p0) / (calls + m)
    if kind == "wilson":
        # lower bound of the Wilson interval: a high rate on few calls is
        # pulled down further than the same rate on many
        p = hits / calls
        z2 = WILSON_Z ** 2
        centre = p + z2 / (2 * calls)
        half = WILSON_Z * np.sqrt((p * (1 - p) + z2 / (4 * calls)) / calls)
        return (centre - half) / (1 + z2 / calls)
    sys.exit(f"unknown estimator {kind}")


# ------------------------------------------------------------- the walk forward
def one_cutoff(df, cutoff, nxt):
    prior = df[df["post_date"] < cutoff]
    test = df[(df["post_date"] >= cutoff) & (df["post_date"] < nxt)]
    if prior.empty or test.empty:
        return None

    g = prior.groupby("user_id")["hit"].agg(["size", "sum"])
    g.columns = ["calls", "hits"]
    g = g[g["calls"] >= MIN_CALLS]
    if len(g) < N_DECILES * 20:
        return None

    calls = g["calls"].to_numpy(float)
    hits = g["hits"].to_numpy(float)
    p0 = float(hits.sum() / calls.sum())          # base rate before the cutoff
    m = moment_prior_strength(hits, calls, p0)

    rows = []
    for kind in ESTIMATORS:
        s = pd.Series(score(kind, hits, calls, p0, m), index=g.index)
        # equal author counts per decile, as in the Milestone 6 table
        dec = pd.qcut(s.rank(method="first"), N_DECILES, labels=False)
        d = test.merge(pd.DataFrame({"decile": dec}), left_on="user_id",
                       right_index=True, how="inner")
        if d.empty:
            continue
        acc = d.groupby("decile")["hit"].mean()
        n = d.groupby("decile")["hit"].size()
        if len(acc) < N_DECILES:
            continue
        rho = float(np.corrcoef(acc.index.to_numpy(float), acc.to_numpy())[0, 1])
        rows.append(dict(
            cutoff=str(cutoff.date()), estimator=kind, m=m, p0=p0,
            gap=float((acc.iloc[-1] - acc.iloc[0]) * 100),
            rho=rho,
            best_decile=int(acc.idxmax()),
            top_acc=float(acc.iloc[-1] * 100),
            bot_acc=float(acc.iloc[0] * 100),
            top_calls=int(n.iloc[-1]), authors=len(g)))
    return rows


def run(db_path):
    conn = sqlite3.connect(db_path)
    df = load(conn)
    rows = []
    for i in range(len(CUTOFFS) - 1):
        c, nxt = pd.Timestamp(CUTOFFS[i]), pd.Timestamp(CUTOFFS[i + 1])
        r = one_cutoff(df, c, nxt)
        if r:
            rows.extend(r)
    res = pd.DataFrame(rows)
    if res.empty:
        sys.exit("no cutoff produced a usable result")

    print("=" * 78)
    print("PRE-REGISTERED 7 SEPTEMBER 2026, declared before this file existed")
    print("=" * 78)
    print("Two estimators, one run each. Predicted: wider top-minus-bottom gap,")
    print("rank correlation above +0.839, top decile becomes the best decile.\n")

    piv = res.pivot(index="cutoff", columns="estimator", values="gap")
    print("Top-minus-bottom decile gap, percentage points, per cutoff\n")
    print(piv[ESTIMATORS].round(2).to_string())

    print(f"\n{'estimator':<12}{'mean gap':>10}{'rho':>8}{'top is best':>13}"
          f"{'prior m':>10}")
    summary = {}
    for k in ESTIMATORS:
        s = res[res["estimator"] == k]
        top_best = int((s["best_decile"] == N_DECILES - 1).sum())
        summary[k] = dict(gap=s["gap"].mean(), rho=s["rho"].mean(),
                          top_best=top_best)
        mval = s["m"].median()
        print(f"{k:<12}{s['gap'].mean():>+10.2f}{s['rho'].mean():>+8.3f}"
              f"{top_best:>10}/12{mval:>10.1f}")

    print(f"\nPrediction 1, the gap widens against raw:")
    print(f"{'':<12}{'delta':>10}{'W+':>8}{'p':>9}   verdict")
    verdicts = {}
    for k in ["eb", "wilson"]:
        d = (res[res.estimator == k].set_index("cutoff")["gap"]
             - res[res.estimator == "raw"].set_index("cutoff")["gap"]).dropna()
        w, p, n = wilcoxon_exact_greater(d.to_numpy())
        ok = bool(np.isfinite(p) and p < 0.05)
        verdicts[k] = dict(p1=ok, delta=d.mean(), p=p)
        print(f"{k:<12}{d.mean():>+10.2f}{w:>8.1f}{p:>9.4f}   "
              f"{'HOLDS' if ok else 'does not hold'}")

    print(f"\nPrediction 2, rank correlation above raw's +{RAW_BASELINE_RHO}:")
    for k in ["eb", "wilson"]:
        rho = summary[k]["rho"]
        ok = rho > RAW_BASELINE_RHO
        verdicts[k]["p2"] = ok
        print(f"{k:<12}{rho:>+10.3f}   {'HOLDS' if ok else 'does not hold'}")

    print(f"\nPrediction 3, the top decile becomes the best decile more often "
          f"than raw ({summary['raw']['top_best']}/12):")
    for k in ["eb", "wilson"]:
        ok = summary[k]["top_best"] > summary["raw"]["top_best"]
        verdicts[k]["p3"] = ok
        print(f"{k:<12}{summary[k]['top_best']:>8}/12   "
              f"{'HOLDS' if ok else 'does not hold'}")

    print("\n" + "-" * 78)
    for k in ["eb", "wilson"]:
        v = verdicts[k]
        held = sum([v["p1"], v["p2"], v["p3"]])
        if held >= 2 and v["p1"]:
            out = "SUPPORTED"
        elif held >= 1:
            out = "inconclusive, fewer than the declared bar"
        else:
            out = "NOT SUPPORTED"
        print(f"{k:<12}{held}/3 predictions hold, gap test "
              f"{'significant' if v['p1'] else 'not significant'}  ->  {out}")
    print("Support required at least two of three WITH the gap test "
          "significant, declared in advance.")

    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"\nall {len(res)} rows written to {OUT.relative_to(REPO_ROOT)}, "
          f"none omitted")

    pd.DataFrame([{
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "shrinkage_test.py", "status": "PRE-REGISTERED 7 Sep",
        "question": "does shrinking sparse authors toward the base rate "
                    "improve the trust ranking",
        "windows": "12 quarterly cutoffs, 2020 to 2022",
        "signals": ", ".join(ESTIMATORS),
        "n_results": len(res),
        "any_significant_block_boot": bool(any(verdicts[k]["p1"]
                                               for k in verdicts)),
    }]).to_csv(ATTEMPT_LOG, mode="a", index=False,
               header=not ATTEMPT_LOG.exists())
    print(f"attempt appended to {ATTEMPT_LOG.relative_to(REPO_ROOT)}")
    return res


def self_test():
    """A realistic top-decile author, not an extreme one.

    9 of 10 was the wrong test case: at a 50 percent base rate that record has
    about a 1 percent chance of happening by luck, so it IS strong evidence and
    no sane estimator should demote it. The authors actually causing the
    problem look like 7 of 10, which is unremarkable.
    """
    calls = np.array([10.0, 10.0, 500.0, 500.0])
    hits = np.array([7.0, 3.0, 280.0, 220.0])   # 70%, 30%, 56%, 44%
    p0 = float(hits.sum() / calls.sum())
    m = 50.0

    raw = score("raw", hits, calls, p0, m)
    assert raw[0] > raw[2], "raw ranks the 7-of-10 author above the 56% heavy poster, which is the problem"

    # both must demote the sparse GOOD author, which is the whole point
    for kind in ("eb", "wilson"):
        sc = score(kind, hits, calls, p0, m)
        assert sc[2] > sc[0], f"{kind} did not demote the sparse 70% author"
        assert abs(sc[2] - raw[2]) < abs(sc[0] - raw[0]), \
            f"{kind} moved the dense author more than the sparse one"

    # but they differ at the BOTTOM, and the difference changes how a widened
    # gap must be read.
    #
    # eb is symmetric: it pulls the sparse 30% author UP toward the base rate,
    # above the dense 44% author, because 3 of 10 is weak evidence of being bad
    # while 220 of 500 is strong evidence.
    eb = score("eb", hits, calls, p0, m)
    assert eb[1] > eb[3], "eb should pull the sparse bad author toward the mean"

    # wilson is one-sided: it penalises uncertainty downward always, so the
    # sparse bad author is pushed further DOWN. That means a wider gap under
    # wilson may partly reflect sparse authors being swept into the bottom
    # decile rather than the top decile getting cleaner. Read its gap with that
    # in mind.
    wil = score("wilson", hits, calls, p0, m)
    assert wil[1] < wil[3], "wilson should push the sparse bad author down"

    wil = score("wilson", hits, calls, p0, m)
    assert (wil <= raw + 1e-9).all(), "a lower bound must never exceed the point estimate"

    # a genuinely strong sparse record should survive: 10 of 10 is not luck
    strong = score("eb", np.array([10.0, 280.0]), np.array([10.0, 500.0]), 0.5, 5.0)
    assert strong[0] > strong[1], "a 10-of-10 record was over-shrunk at low m"

    m1 = moment_prior_strength(np.array([80.0, 20.0]), np.array([100.0, 100.0]), 0.5)
    assert np.isfinite(m1) and m1 > 0, f"prior strength wrong ({m1})"
    m2 = moment_prior_strength(np.array([50.0, 50.0]), np.array([100.0, 100.0]), 0.5)
    assert not np.isfinite(m2), f"no-signal case should shrink everything ({m2})"

    print("self-test passed: raw ranks a 7-of-10 author above a 56% heavy "
          "poster, both estimators reverse that, sparse authors move more than "
          "dense ones, Wilson never exceeds the point estimate, a 10-of-10 "
          "record survives, prior strength behaves at both extremes")


def main():
    ap = argparse.ArgumentParser(description="pre-registered shrinkage test")
    ap.add_argument("--db-path", default=str(DB_PATH))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    run(a.db_path)


if __name__ == "__main__":
    main()
