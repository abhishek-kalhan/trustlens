"""
regime_analysis.py

Is the trust advantage regime dependent? Milestone 8, exploratory.

EXPLORATORY. Written after the registered H2 result was known to be null. It
does not change that verdict. Every run appends itself to
artifacts/attempt_log.csv.

Why this exists
---------------
Prof. Marpaung asked for the walk forward to show how accuracy shifts as market
conditions change, across the COVID crash, the meme stock period and the 2022
bear market. The pooled H2 test answers "does trust weighting help on average"
and the answer is no. This asks a different question: does it help in some
conditions and hurt in others, in a way that cancels to nothing when pooled?

Hand labelled regimes are not good enough
-----------------------------------------
An earlier pass at this named each round "COVID crash", "meme mania" and so on
by hand, after the results were visible. Those labels are a free parameter
chosen by the person who already knew which rounds looked good, which is
exactly the kind of choice this project has spent a lot of effort removing
elsewhere. They are not used here.

Instead each round gets objective numbers computed from the price data alone,
with no reference to how the models did:

    vol          mean across tickers of the daily return standard deviation
    dispersion   mean across days of the cross sectional spread of returns
    market_ret   mean daily equal weight return, the trend
    abs_trend    absolute value of the above, trend strength regardless of sign

Contemporaneous and lagged, and the difference matters
------------------------------------------------------
Each measure is computed two ways.

    same quarter     describes the period the model was scored in. Answers
                     "trust weighting works in calm markets". Descriptive only:
                     you cannot know a quarter's volatility at its start.
    prior quarter    computed on the quarter BEFORE the cutoff, so it was
                     knowable in advance. Answers "you could have predicted
                     when to trust the trust weighting", which is a much
                     stronger and more useful claim.

Both are reported. The prior quarter row is the one that would matter.

Multiplicity
------------
4 measures x 2 lags x 2 horizons is 16 correlations on 12 data points. Some
will look significant by chance. Every one is printed, the count is printed,
and a Bonferroni threshold is printed next to the raw p values. Nothing is
selected.

With 12 rounds this is a weak test by construction. It can suggest a pattern
worth confirming on the untouched 2023 onward data. It cannot establish one.

Usage:
    python regime_analysis.py
    python regime_analysis.py --self-test
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import CUTOFFS, SPAN_END  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACT = REPO_ROOT / "artifacts" / "model_features.csv.gz"
ATTEMPT_LOG = REPO_ROOT / "artifacts" / "attempt_log.csv"
OUT = REPO_ROOT / "artifacts" / "regime_analysis.csv"

PRED = {1: REPO_ROOT / "artifacts" / "predictions.csv",
        3: REPO_ROOT / "artifacts" / "predictions_h3.csv"}
MEASURES = ["vol", "dispersion", "market_ret", "abs_trend"]

# ---------------------------------------------------------------------------
# PRE-DECLARED, 6 September 2026, written before the test was run.
#
# The four market measures above found nothing. They describe the market. They
# say nothing about the thing trust scoring actually depends on, which is the
# author population.
#
# Hypothesis, stated in advance
#   A trust score is an author's past accuracy. It can only help on posts by
#   authors we already have a history for. If a quarter's posts come largely
#   from authors who appeared after the cutoff, the trust weighting is being
#   applied to a crowd it knows nothing about, and it should add nothing.
#
# Prediction, stated in advance
#   coverage    POSITIVE correlation with the trust advantage. More of the
#               quarter's posts coming from already scored authors should mean
#               a larger advantage.
#   fallback    NEGATIVE correlation. A high fallback rate means a trust tier
#               was empty and got filled with the plain crowd average, which
#               makes the trust arm collapse toward the unweighted one.
#
# Both are point in time by construction: scored_share and the fallback flags
# are computed per ticker per day from history available on that day, so
# unlike the market measures these need no lagged variant and could be acted
# on in real time.
#
# What would count as support, stated in advance
#   Four tests, two measures by two horizons. Bonferroni threshold 0.0125.
#   Given roughly forty exploratory tests already run today, a raw p under
#   0.05 here is SUGGESTIVE ONLY. To be called a finding it must hold at BOTH
#   horizons with the predicted sign, and then replicate on the untouched 2023
#   onward data. A single surviving cell is not a result.
# ---------------------------------------------------------------------------
COVERAGE = ["coverage", "fallback"]
N_PERM = 10000
SEED = 20260906
# the contribution arm against the arm it has to beat, which is H2 stated per
# round instead of pooled
ARM_A, ARM_B = "trust", "sentiment"


def rank_auc(x, y):
    y = np.asarray(y)
    if y.min() == y.max():
        return np.nan
    r = pd.Series(np.asarray(x)).rank().to_numpy()
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def round_advantage(horizon):
    """Macro AUC of trust minus sentiment, per round. Macro means score each
    ticker then average over tickers, which is what the design registers."""
    path = PRED[horizon]
    if not path.exists():
        sys.exit(f"{path} not found. Produce it with:\n"
                 f"    python train_lstm.py --rounds all --model logistic "
                 f"--features pruned"
                 f"{'' if horizon == 1 else f' --horizon {horizon}'} "
                 f"--dump-predictions")
    d = pd.read_csv(path, dtype={"date": str})
    per = (d[d["arm"].isin([ARM_A, ARM_B])]
           .groupby(["cutoff", "arm", "ticker"])
           .apply(lambda g: rank_auc(g["prob"], g["y_true"]),
                  include_groups=False)
           .rename("auc").reset_index())
    macro = per.groupby(["cutoff", "arm"])["auc"].mean().unstack()
    return (macro[ARM_A] - macro[ARM_B]).rename("advantage")


def author_coverage():
    """Per ticker per day, how much of the crowd we have a trust history for.

    scored_share is the share of that day's posts written by authors already
    carrying enough resolved calls to be scored. The fallback flags mark days
    where a trust tier was empty and had to be filled with the day's plain
    crowd share. Both are computed point in time, from history available on
    the day, so neither peeks forward.
    """
    df = pd.read_csv(EXTRACT, usecols=["ticker", "date", "min_calls",
                                       "scored_share", "flag_top_fallback",
                                       "flag_bot_fallback"],
                     dtype={"date": str})
    df = df[df["min_calls"] == 10].copy()
    df["fallback"] = ((df["flag_top_fallback"] == 1) |
                      (df["flag_bot_fallback"] == 1)).astype(float)
    return df.rename(columns={"scored_share": "coverage"})


def coverage_window(cov, start, end):
    w = cov[(cov["date"] >= start) & (cov["date"] < end)]
    if w.empty:
        return {m: np.nan for m in COVERAGE}
    return {m: float(w[m].mean()) for m in COVERAGE}


def prices():
    if not EXTRACT.exists():
        sys.exit(f"{EXTRACT} not found. Rebuild with build_sequences.py --export")
    df = pd.read_csv(EXTRACT, usecols=["ticker", "date", "min_calls", "close"],
                     dtype={"date": str})
    df = df[df["min_calls"] == 10].sort_values(["ticker", "date"])
    df["ret"] = df.groupby("ticker", sort=False)["close"].pct_change()
    return df.dropna(subset=["ret"])


def measure_window(px, start, end):
    """Objective description of one window, from prices only. Nothing here
    looks at how any model performed."""
    w = px[(px["date"] >= start) & (px["date"] < end)]
    if w.empty or w["date"].nunique() < 10:
        return {m: np.nan for m in MEASURES}
    daily = w.groupby("date")["ret"]
    eq = daily.mean()
    return {
        "vol": float(w.groupby("ticker")["ret"].std().mean()),
        "dispersion": float(daily.std().mean()),
        "market_ret": float(eq.mean()),
        "abs_trend": float(abs(eq.mean())),
    }


def prior_quarter(cutoff):
    """The window immediately before this round's cutoff, same length as a
    test quarter, so it is knowable on the cutoff date."""
    c = pd.Timestamp(cutoff)
    return str((c - pd.DateOffset(months=3)).date()), cutoff


def build_table(px):
    rows = []
    cov = author_coverage()
    for c in CUTOFFS:
        same = measure_window(px, c, SPAN_END[c])
        ps, pe = prior_quarter(c)
        prior = measure_window(px, ps, pe)
        # point in time already, so it enters once under "same" only
        rows.append(dict(cutoff=c,
                         **{f"same_{k}": v for k, v in same.items()},
                         **{f"prior_{k}": v for k, v in prior.items()},
                         **{f"same_{k}": v for k, v in
                            coverage_window(cov, c, SPAN_END[c]).items()}))
    return pd.DataFrame(rows).set_index("cutoff")


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def perm_p(a, b, n_perm=N_PERM, seed=SEED):
    """Permutation test. With 12 points a parametric p value is not credible;
    shuffling the pairing is exact enough and assumes nothing."""
    obs = spearman(a, b)
    if not np.isfinite(obs):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = np.asarray(b)
    hits = sum(abs(spearman(a, rng.permutation(b))) >= abs(obs)
               for _ in range(n_perm))
    return obs, (hits + 1) / (n_perm + 1)


def run(n_perm):
    print("=" * 78)
    print("EXPLORATORY ANALYSIS, NOT A REGISTERED RESULT")
    print("=" * 78)
    print("Asks whether the trust advantage depends on market conditions, which")
    print("is what Prof. Marpaung asked the walk forward to show. Regimes are")
    print("measured from prices only. The hand written labels from the earlier")
    print("pass are deliberately not used: they were chosen after seeing which")
    print("rounds looked good.\n")

    px = prices()
    tab = build_table(px)
    adv = {h: round_advantage(h) for h in PRED}

    print("Per round: objective conditions and the trust advantage\n")
    show = tab[["same_vol", "same_dispersion", "same_market_ret",
                "same_coverage", "same_fallback"]].copy()
    for h in sorted(adv):
        show[f"adv_{h}d"] = adv[h]
    print(show.round(4).to_string())

    rows = []
    for h in sorted(adv):
        a = adv[h].reindex(tab.index).to_numpy()
        for lag, measures in (("same", MEASURES + COVERAGE),
                              ("prior", MEASURES)):
            for m in measures:
                b = tab[f"{lag}_{m}"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                r, p = perm_p(a[ok], b[ok], n_perm)
                rows.append(dict(horizon=h, lag=lag, measure=m, n=int(ok.sum()),
                                 spearman=r, p_perm=p))
    res = pd.DataFrame(rows)

    n_tests = len(res)
    bonf = 0.05 / n_tests
    print("\nPRE-DECLARED for the two coverage rows: coverage positive,")
    print("fallback negative. Both must hold at BOTH horizons to count as")
    print("suggestive, and must then replicate on 2023+ to count as a finding.")
    print(f"\nCorrelation of the trust advantage with conditions")
    print(f"{n_tests} tests on {len(tab)} rounds. Bonferroni threshold "
          f"{bonf:.4f}. Every test is shown.\n")
    print(f"{'horizon':<9}{'window':<8}{'measure':<14}{'spearman':>10}"
          f"{'perm p':>9}   verdict")
    for _, r in res.iterrows():
        if not np.isfinite(r["p_perm"]):
            v = "n/a"
        elif r["p_perm"] < bonf:
            v = "SURVIVES correction"
        elif r["p_perm"] < 0.05:
            v = "raw p<0.05 only, not after correction"
        else:
            v = "not proven"
        print(f"{int(r['horizon']):<9}{r['lag']:<8}{r['measure']:<14}"
              f"{r['spearman']:>+10.3f}{r['p_perm']:>9.4f}   {v}")

    print(f"\n'same' describes the quarter the model was scored in and cannot")
    print(f"be known at its start, so it is descriptive only. 'prior' uses the")
    print(f"quarter before the cutoff and was knowable in advance, so only a")
    print(f"'prior' result could ever be acted on. Read them differently.")
    print(f"\nTwelve rounds is a weak test by construction. Anything here is a")
    print(f"pattern to confirm on the untouched 2023 onward data, not a finding.")

    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"\nall {n_tests} tests written to {OUT.relative_to(REPO_ROOT)}, "
          f"none omitted")

    ATTEMPT_LOG.parent.mkdir(exist_ok=True)
    pd.DataFrame([{
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "regime_analysis.py", "status": "EXPLORATORY",
        "question": "is the trust advantage correlated with objective market "
                    "conditions across the 12 rounds",
        "windows": "12 walk forward rounds, 2020 to 2022",
        "signals": f"{ARM_A} minus {ARM_B}, macro AUC",
        "n_results": n_tests,
        "any_significant_block_boot": bool((res["p_perm"] < bonf).any()),
    }]).to_csv(ATTEMPT_LOG, mode="a", index=False,
               header=not ATTEMPT_LOG.exists())
    print(f"attempt appended to {ATTEMPT_LOG.relative_to(REPO_ROOT)}")
    return res


def self_test():
    rng = np.random.default_rng(0)
    n = 12
    x = rng.normal(size=n)
    planted = 2 * x + rng.normal(0, 0.3, n)          # strongly related
    noise = rng.normal(size=n)                        # not related

    r, p = perm_p(planted, x, n_perm=2000)
    assert r > 0.8 and p < 0.01, f"planted relationship missed (r={r}, p={p})"
    r2, p2 = perm_p(noise, x, n_perm=2000)
    assert p2 > 0.05, f"noise came out significant (r={r2}, p={p2})"
    # sign must flip with the input, not be an artefact of ranking
    r3, _ = perm_p(-planted, x, n_perm=500)
    assert r3 < -0.8, f"correlation sign is wrong ({r3})"

    px = pd.DataFrame({"ticker": ["A"] * 30 + ["B"] * 30,
                       "date": [f"2020-01-{d+1:02d}" for d in range(30)] * 2,
                       "ret": list(rng.normal(0, 0.01, 60))})
    m = measure_window(px, "2020-01-01", "2020-02-01")
    assert all(np.isfinite(v) for v in m.values()), m
    assert m["abs_trend"] == abs(m["market_ret"]), "abs_trend is not |trend|"
    thin = measure_window(px, "2020-01-01", "2020-01-05")
    assert all(np.isnan(v) for v in thin.values()), \
        "a window with too few days was measured anyway"

    print(f"self-test passed: planted relationship found (rho {r:+.2f}, "
          f"p {p:.4f}), noise not (p {p2:.3f}), sign correct, "
          f"thin windows rejected")


def main():
    ap = argparse.ArgumentParser(description="regime dependence of the trust advantage")
    ap.add_argument("--perm", type=int, default=N_PERM)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    run(a.perm)


if __name__ == "__main__":
    main()
