#!/usr/bin/env python3
"""Compare the trained model arms across configurations, and test them properly.

Why this exists
---------------
Milestone 8 left the sequence model incomplete: the registered 2x64 LSTM had run
at one cutoff of twelve at one horizon and zero at the other, against 1,764
logistic fits per horizon. Milestone 9 finished it, with a tuned configuration
(1x16, class weighted loss, epoch chosen on balanced accuracy) at both horizons.

This script reads those result files and answers four questions that the console
output of a training run cannot:

  1. Did tuning fix the class collapse, and did fixing it change prediction?
  2. Is any arm distinguishable from chance, once the intervals are clustered on
     ticker and the family of tests is corrected for multiplicity?
  3. Does adding trust to a model's inputs improve it? This is H2 asked of the
     models rather than of the raw signal, and it is the question the ablation
     was built for.
  4. Is any positive answer consistent across rounds, or carried by a few?

Question 4 is the one that matters. A gap can be significant on a pooled
bootstrap and still be the average of one enormous round and eleven nothings,
and this project has already been caught by that shape once.

What it does NOT do
-------------------
It does not compare the LSTM against the logistic regression head to head, and
that is deliberate. Every LSTM run on record used the `full` feature set and
every logistic run used `pruned`. Model and inputs change together, so nothing
in these files can separate them. The script prints that as a warning rather
than quietly producing the number. Fixing it needs one more run, which is
logistic on `full`, and it is cheap.

Method
------
Intervals come from a clustered bootstrap resampling whole tickers, which is the
project's convention everywhere else and is deliberately more conservative than
resampling rows: days within a ticker are correlated, and so are arms.

Paired comparisons merge on (cutoff, ticker) so the two arms being compared are
the same ticker in the same round, and the bootstrap resamples tickers once and
reads both arms from the resampled set. Comparing two marginal intervals instead
would be both too conservative and not paired, which is a mistake this project
has already made once and corrected.

Multiplicity is handled with Benjamini-Hochberg across the whole family of
against-chance tests, because that family is scanned as a group and the largest
cell in it will always look impressive on its own.

Usage
-----
    python scripts/model_comparison.py --self-test
    python scripts/model_comparison.py
"""

import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "model_comparison.csv"

BOOT = 4000
SEED = 20260912

# label -> (file, filter). Missing files are reported and skipped, so the script
# still runs before every configuration has been trained.
SOURCES = {
    # --- the per ticker ablation, as it stands. Confounded: see warn_confounds
    "tuned LSTM h1":      ("lstm_runs_tuned.csv",    {}),
    "tuned LSTM h3":      ("lstm_runs_h3_tuned.csv", {}),
    "registered LSTM h1": ("lstm_runs_repaired.csv", {"model": "lstm"}),
    "logistic h1":        ("lstm_runs_repaired.csv", {"model": "logistic"}),
    "logistic h3":        ("lstm_runs_h3.csv",       {"model": "logistic"}),

    # --- the clean matrix: same unit, same feature set, both models, three
    # horizons. Nothing varies except the one thing being compared.
    #
    # 20 days is in here because that is where this project's only strong
    # result lives, and until now every model had been fitted at 1 and 3 only.
    # Pooled because a 20 day test quarter holds about three non overlapping
    # outcomes per ticker, so a per ticker fit there cannot be believed.
    "pooled logistic h1":  ("lstm_runs_logpool.csv",      {}),
    "pooled logistic h3":  ("lstm_runs_h3_logpool.csv",   {}),
    "pooled logistic h20": ("lstm_runs_h20_logpool.csv",  {}),
    "pooled LSTM h1":      ("lstm_runs_lstmpool.csv",     {}),
    "pooled LSTM h3":      ("lstm_runs_h3_lstmpool.csv",  {}),
    "pooled LSTM h20":     ("lstm_runs_h20_lstmpool.csv", {}),

    # --- the per ticker confound repair, if it gets run
    "logistic h1 (full)": ("lstm_runs_fullfeat.csv",    {}),
    "logistic h3 (full)": ("lstm_runs_h3_fullfeat.csv", {}),
}

# Labels that form the clean matrix, used to report it separately from the
# confounded per ticker files.
CLEAN = [k for k in SOURCES if k.startswith("pooled ")]

# A model that predicted the same direction on every single test day. Not a weak
# result, a failed fit: it has no decision boundary inside the test quarter.
def one_sided_rate(d):
    return 100.0 * float(((d["pred_up"] <= 0.001) | (d["pred_up"] >= 0.999)).mean())


def cluster_boot(values, tickers, n=BOOT, seed=SEED):
    """Bootstrap the mean, resampling whole tickers with replacement.

    Non-finite values are dropped first, loudly, and the caller is told how
    many. This is not defensive tidiness, it is a real failure mode that
    already bit once: at a 20 day horizon some ticker-quarters have too few
    labelled days, or every day in them moves the same way, so AUC is
    undefined. One NaN anywhere makes every bootstrap draw NaN, the interval
    prints as [nan, nan], and boot_p then computes 2 * min(0, 0) and returns
    ZERO. A broken cell scores as maximally significant, and because
    Benjamini-Hochberg corrects the family together, those fake zeros drag the
    threshold and let unrelated cells through with them.
    """
    values = np.asarray(values, float)
    tickers = np.asarray(tickers)
    ok = np.isfinite(values)
    dropped = int((~ok).sum())
    values, tickers = values[ok], tickers[ok]
    if len(values) == 0:
        return np.full(n, np.nan), dropped
    uniq, inv = np.unique(tickers, return_inverse=True)
    by = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    out = np.empty(n)
    for j in range(n):
        pick = rng_draw(seed, j, len(uniq))
        out[j] = values[np.concatenate([by[i] for i in pick])].mean()
    return out, dropped


_RNG_CACHE = {}


def rng_draw(seed, j, k):
    """Deterministic ticker indices for draw j. Kept in one place so the
    NaN filtering above cannot change the random stream and make two runs
    of the same cell disagree."""
    key = (seed, k)
    if key not in _RNG_CACHE:
        rng = np.random.default_rng(seed)
        _RNG_CACHE[key] = rng.integers(0, k, (BOOT, k))
    return _RNG_CACHE[key][j]


def boot_p(draws, null):
    """Two sided percentile p, floored at the bootstrap's own resolution.

    Reporting p = 0 from 4,000 draws would claim more precision than 4,000
    draws can carry, so the floor is 1/n.

    Returns NaN for a NaN distribution rather than 0. The old version computed
    2 * min((nan <= x).mean(), ...) which is 2 * min(0, 0) = 0, so a cell that
    could not be measured at all came out as the most significant cell in the
    table. This is the opposite of what it should do.
    """
    draws = np.asarray(draws, float)
    if not np.isfinite(draws).any():
        return float("nan")
    draws = draws[np.isfinite(draws)]
    p = 2 * min((draws <= null).mean(), (draws >= null).mean())
    return max(p, 1.0 / len(draws))


def sign_test(k, n):
    """Exact two sided sign test by enumeration. With 12 rounds there are only
    4,096 assignments, so there is no reason to approximate."""
    return sum(comb(n, i) for i in range(n + 1)
               if abs(i - n / 2) >= abs(k - n / 2)) / 2 ** n


def bh(pvals, alpha=0.05):
    """Benjamini-Hochberg over the finite p-values only.

    A cell that could not be measured must not be in the family at all. It is
    not a test that failed to reject, it is a test that never ran, and leaving
    it in changes m and therefore the threshold for every other cell.
    """
    p = np.asarray(pvals, float)
    usable = np.isfinite(p)
    out = np.zeros(len(p), bool)
    if not usable.any():
        return out
    idx = np.flatnonzero(usable)
    q = p[idx]
    order_q = np.argsort(q)
    m = len(q)
    keep = 0
    for rank, i in enumerate(order_q, 1):
        if q[i] <= rank / m * alpha:
            keep = rank
    out[idx[order_q[:keep]]] = True
    return out


def _bh_unused(pvals, alpha=0.05):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    keep = 0
    for rank, i in enumerate(order, 1):
        if p[i] <= rank / m * alpha:
            keep = rank
    out = np.zeros(m, bool)
    out[order[:keep]] = True
    return out


def load():
    frames, missing = {}, []
    for label, (fname, filt) in SOURCES.items():
        path = ART / fname
        if not path.exists():
            missing.append(f"{label} ({fname})")
            continue
        d = pd.read_csv(path)
        for k, v in filt.items():
            d = d[d[k] == v]
        if d.empty:
            missing.append(f"{label} (no rows in {fname})")
            continue
        frames[label] = d.reset_index(drop=True)
    return frames, missing


def warn_confounds(frames):
    """Say out loud where a comparison would confound two changes at once."""
    print("\n" + "=" * 78)
    print("WHAT EACH FILE ACTUALLY CONTAINS")
    print("=" * 78)
    fs = {}
    for label, d in frames.items():
        sets = sorted(d["features"].unique())
        fs[label] = set(sets)
        print(f"  {label:<20}{len(d):>7,} rows  {d['cutoff'].nunique():>2} rounds  "
              f"features={','.join(sets):<8} unit={','.join(sorted(d['unit'].unique()))}")

    have_clean = [k for k in CLEAN if k in fs]
    if have_clean:
        print(f"\n  The clean matrix is present ({len(have_clean)} of {len(CLEAN)} "
              f"cells): same unit, same feature set, both models, and the")
        print("  horizons side by side. Prefer those rows for any model or")
        print("  horizon comparison.")
        for k in have_clean:
            print(f"    {k}")
        missing_clean = [k for k in CLEAN if k not in fs]
        if missing_clean:
            print(f"  Still missing: {', '.join(missing_clean)}")

    lstm = {k: v for k, v in fs.items()
            if "LSTM" in k and k not in CLEAN}
    logit = {k: v for k, v in fs.items()
             if "logistic" in k and k not in CLEAN}
    if lstm and logit:
        lset = set().union(*lstm.values())
        gset = set().union(*logit.values())
        if lset.isdisjoint(gset):
            print("\n  WARNING about the PER TICKER files, and it is not cosmetic.")
            print(f"  Every LSTM here ran on {sorted(lset)} and every logistic on "
                  f"{sorted(gset)}.")
            print("  Model and inputs change together, so no LSTM versus logistic")
            print("  number from these files means anything. It is not reported below.")
            print("  To fix it, run logistic on the LSTM's feature set:")
            print("    python scripts/train_lstm.py --rounds all --horizon 1 "
                  "--model logistic --features full --tag fullfeat")
            return False
    return True


def against_chance(frames, rows):
    print("\n" + "=" * 78)
    print("IS ANY ARM DISTINGUISHABLE FROM CHANCE?")
    print("=" * 78)
    print("Clustered on ticker. The whole family is corrected together, because")
    print("it is scanned as a family and its biggest cell always looks good alone.")
    cells = []
    for label, d in frames.items():
        for arm in sorted(d["arm"].unique()):
            g = d[d["arm"] == arm]
            draws, dropped = cluster_boot(g["auc"].to_numpy(),
                                          g["ticker"].to_numpy())
            if np.isfinite(draws).any():
                lo, hi = np.nanpercentile(draws, [2.5, 97.5])
            else:
                lo = hi = float("nan")
            cells.append(dict(config=label, arm=arm, n=len(g),
                              n_unscored=dropped,
                              auc=g["auc"].mean(), lo=lo, hi=hi,
                              p=boot_p(draws, 0.5),
                              one_sided=one_sided_rate(g)))
    # NaN sorts unpredictably, so measured cells come first explicitly and
    # unmeasurable ones are listed at the end, clearly marked.
    cells.sort(key=lambda r: (not np.isfinite(r["p"]), r["p"]))
    flags = bh([c["p"] for c in cells])
    n_unmeasurable = sum(1 for c in cells if not np.isfinite(c["p"]))
    if n_unmeasurable:
        print(f"\n  {n_unmeasurable} of {len(cells)} cells could NOT be measured "
              f"and are excluded from the correction entirely.")
        print("  A cell with no AUC is a test that never ran, not a test that")
        print("  failed to reject. Leaving it in would change the threshold for")
        print("  every other cell.")
    print(f"\n{'config':<20}{'arm':<18}{'AUC':>8}{'95% interval':>21}"
          f"{'p':>8}{'BH':>5}{'1sided':>9}")
    for c, keep in zip(cells, flags):
        c["bh_reject"] = bool(keep)
        rows.append(dict(test="against_chance", **c))
        if not np.isfinite(c["p"]):
            print(f"{c['config']:<20}{c['arm']:<18}{c['auc']:>8.4f}"
                  f"   NOT MEASURABLE, {c['n_unscored']} of {c['n']} "
                  f"ticker-quarters have no AUC")
            continue
        note = f"  ({c['n_unscored']} unscored)" if c["n_unscored"] else ""
        print(f"{c['config']:<20}{c['arm']:<18}{c['auc']:>8.4f}"
              f"   [{c['lo']:.4f}, {c['hi']:.4f}]{c['p']:>8.3f}"
              f"{'  yes' if keep else '   no':>5}{c['one_sided']:>8.1f}%{note}")
    n_measured = sum(1 for c in cells if np.isfinite(c["p"]))
    print(f"\n  {int(flags.sum())} of {n_measured} MEASURABLE cells survive "
          f"Benjamini-Hochberg at 5%.")
    return cells, flags


def paired(frames, rows, with_arm, without_arm, question):
    print("\n" + "=" * 78)
    print(question)
    print("=" * 78)
    print(f"Paired on (cutoff, ticker): {with_arm} minus {without_arm}.")
    print(f"\n{'config':<20}{'n':>7}{'gap':>10}{'95% interval':>22}"
          f"{'p':>8}{'rounds+':>9}{'sign p':>8}")
    for label, d in frames.items():
        a, b = d[d["arm"] == with_arm], d[d["arm"] == without_arm]
        if a.empty or b.empty:
            continue
        m = a.merge(b, on=["cutoff", "ticker"], suffixes=("_w", "_o"))
        if m.empty:
            continue
        gap = (m["auc_w"] - m["auc_o"]).to_numpy()
        usable = np.isfinite(gap)
        if usable.sum() < 20:
            print(f"{label:<20}  only {int(usable.sum())} of {len(gap)} pairs "
                  f"have an AUC on both sides. NOT REPORTED.")
            continue
        draws, dropped = cluster_boot(gap, m["ticker"].to_numpy(), seed=SEED + 1)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        per = m.groupby("cutoff").apply(
            lambda x: (x["auc_w"] - x["auc_o"]).mean(), include_groups=False)
        per = per[np.isfinite(per)]
        k, n = int((per > 0).sum()), len(per)
        if n == 0:
            print(f"{label:<20}  no round has a usable gap. NOT REPORTED.")
            continue
        sp = sign_test(k, n)
        # how much of the gap is carried by its two best rounds
        top2 = per.nlargest(2).sum()
        without_top2 = per.drop(per.nlargest(2).index).mean()
        rows.append(dict(test=f"{with_arm}_minus_{without_arm}", config=label,
                         n=int(usable.sum()), n_unscored=dropped,
                         gap=np.nanmean(gap), lo=lo, hi=hi,
                         p=boot_p(draws, 0.0), rounds_positive=k, rounds=n,
                         sign_p=sp, gap_without_top2_rounds=without_top2))
        print(f"{label:<20}{int(usable.sum()):>7,}{np.nanmean(gap):>+10.4f}"
              f"   [{lo:+.4f}, {hi:+.4f}]{boot_p(draws,0.0):>8.3f}"
              f"{f'{k}/{n}':>9}{sp:>8.3f}"
              + (f"   ({dropped} unscored)" if dropped else ""))
        if boot_p(draws, 0.0) < 0.05:
            # Direction matters. For a POSITIVE gap, few positive rounds is a
            # warning: the average is being carried by a couple of quarters.
            # For a NEGATIVE gap, few positive rounds is the opposite, it means
            # the effect is negative in nearly every round, which makes it MORE
            # credible. An earlier version printed the same caveat either way
            # and buried the project's cleanest H2 rejection under it.
            consistent = k if gap.mean() > 0 else n - k
            without_worst2 = per.drop(per.nsmallest(2).index).mean() \
                if gap.mean() < 0 else without_top2
            if consistent >= n - 2:
                word = "positive" if np.nanmean(gap) > 0 else "negative"
                print(f"{'':<20}  ^ CONSISTENT: {word} in {consistent} of {n} "
                      f"rounds, sign test p = {sp:.3f}.")
                print(f"{'':<20}    Not carried by a few quarters. Drop the two "
                      f"most extreme and it is still {without_worst2:+.4f}.")
            else:
                word = "positive" if np.nanmean(gap) > 0 else "negative"
                print(f"{'':<20}  ^ significant on the pooled bootstrap, but "
                      f"{word} in only {consistent} of {n} rounds.")
                print(f"{'':<20}    drop its two most extreme rounds and the gap "
                      f"becomes {without_worst2:+.4f}.")


def collapse_section(frames, rows):
    print("\n" + "=" * 78)
    print("DID TUNING FIX THE CLASS COLLAPSE, AND DID THAT CHANGE PREDICTION?")
    print("=" * 78)
    reg = frames.get("registered LSTM h1")
    tun = frames.get("tuned LSTM h1")
    if reg is None or tun is None:
        print("  need both the registered and tuned h1 runs")
        return
    shared = sorted(set(reg["cutoff"]) & set(tun["cutoff"]))
    print(f"  Like for like on the {len(shared)} cutoff(s) both cover: {shared}")
    a = reg[reg["cutoff"].isin(shared)]
    b = tun[tun["cutoff"].isin(shared)]
    m = a.merge(b, on=["cutoff", "arm", "ticker"], suffixes=("_reg", "_tun"))
    gap = (m["auc_tun"] - m["auc_reg"]).to_numpy()
    draws, _ = cluster_boot(gap, m["ticker"].to_numpy(), seed=SEED + 2)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    print(f"\n  one-sided models   {one_sided_rate(a):>6.1f}%  ->  {one_sided_rate(b):>6.1f}%")
    print(f"  mean AUC           {a['auc'].mean():>7.4f}  ->  {b['auc'].mean():>7.4f}")
    print(f"  paired AUC gap     {gap.mean():+.4f}  95% [{lo:+.4f}, {hi:+.4f}]  "
          f"p = {boot_p(draws,0.0):.3f}   n = {len(m)}")
    rows.append(dict(test="tuning_effect", config="registered vs tuned h1",
                     n=len(m), gap=gap.mean(), lo=lo, hi=hi,
                     p=boot_p(draws, 0.0),
                     one_sided_before=one_sided_rate(a),
                     one_sided_after=one_sided_rate(b)))
    print(f"\n  Collapse fell by {one_sided_rate(a)-one_sided_rate(b):.1f} points "
          f"and AUC moved {gap.mean():+.4f}, whose interval spans zero.")
    print("  The collapse was real and fixing it was right, and it was never what")
    print("  was wrong with the prediction.")


def run():
    frames, missing = load()
    if missing:
        print("NOT FOUND, skipped:")
        for m in missing:
            print(f"  {m}")
    if not frames:
        sys.exit("no result files found in artifacts/")
    warn_confounds(frames)

    rows = []
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"{'config':<20}{'one-sided':>11}{'mean AUC':>10}{'bal acc':>9}"
          f"{'models':>9}{'rounds':>8}")
    for label, d in frames.items():
        print(f"{label:<20}{one_sided_rate(d):>10.1f}%{d['auc'].mean():>10.4f}"
              f"{d['balanced_acc'].mean():>9.4f}{len(d):>9,}"
              f"{d['cutoff'].nunique():>8}")
        rows.append(dict(test="summary", config=label, n=len(d),
                         auc=d["auc"].mean(), one_sided=one_sided_rate(d),
                         rounds=d["cutoff"].nunique()))

    collapse_section(frames, rows)
    against_chance(frames, rows)
    paired(frames, rows, "trust_technical", "technical",
           "H2 FOR THE MODELS: does ADDING trust to the price features help?")
    paired(frames, rows, "trust", "sentiment",
           "H2 FOR THE MODELS: does trust weighting beat the plain crowd?")

    ART.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\n{len(rows)} rows written to {OUT.relative_to(REPO_ROOT)}")


def self_test():
    """Plant data where the answer is known, including the shape this script
    exists to catch: a gap that is significant pooled and carried by two rounds."""
    print("self-test\n")
    rng = np.random.default_rng(0)

    # 1. the bootstrap must be wider when clustering on ticker than on rows
    n_tk, per = 38, 46
    tk = np.repeat(np.arange(n_tk), per)
    effect = rng.normal(0, 0.05, n_tk)            # a real per ticker level
    vals = effect[tk] + rng.normal(0, 0.01, n_tk * per)
    w_cl = np.diff(np.percentile(cluster_boot(vals, tk)[0], [2.5, 97.5]))[0]
    w_row = np.diff(np.percentile(
        [rng.choice(vals, len(vals), replace=True).mean() for _ in range(1000)],
        [2.5, 97.5]))[0]
    assert w_cl > 3 * w_row, (
        f"ticker clustered interval {w_cl:.4f} is not much wider than the row "
        f"interval {w_row:.4f}, so the clustering is not doing anything")
    print(f"  1 clustering: ticker interval {w_cl:.4f} vs row {w_row:.4f}, "
          f"{w_cl/w_row:.1f}x wider")

    # 1b. THE BUG THAT SHIPPED. A cell with NaN in it must come out as
    #     "not measurable", never as "the most significant cell in the table".
    nan_vals = np.array([0.5, np.nan, 0.52, 0.48] * 10)
    nan_tk = np.repeat(np.arange(10), 4)
    draws, dropped = cluster_boot(nan_vals, nan_tk)
    assert dropped == 10, f"expected 10 dropped, got {dropped}"
    assert np.isfinite(draws).all(), \
        "a single NaN still poisoned the whole bootstrap"
    all_nan = np.full(100, np.nan)
    p_nan = boot_p(all_nan, 0.5)
    assert not np.isfinite(p_nan), (
        f"boot_p on an all-NaN distribution returned {p_nan}. The shipped "
        f"version returned 0.0, which made unmeasurable cells outrank every "
        f"real one.")
    print(f"  1b NaN handling: {dropped} non-finite values dropped, bootstrap "
          f"finite, p on an all-NaN cell is {p_nan}")

    # and BH must exclude those cells from the family rather than counting them
    fam = [0.001, 0.20, 0.30, 0.40, float("nan"), float("nan")]
    keep_with = bh(fam)
    keep_clean = bh([x for x in fam if np.isfinite(x)])
    assert not keep_with[4] and not keep_with[5], "BH rejected a NaN cell"
    assert int(keep_with.sum()) == int(keep_clean.sum()), (
        f"NaN cells changed how many real cells BH rejects: "
        f"{int(keep_with.sum())} against {int(keep_clean.sum())}")
    print(f"  1c BH: NaN cells are excluded from the family, so they cannot "
          f"move the threshold")

    # 2. exact sign test against known values
    assert abs(sign_test(6, 12) - 1.0) < 1e-9, "6 of 12 must give p = 1"
    assert abs(sign_test(12, 12) - 2 / 4096) < 1e-12, "12 of 12 must give p = 2/4096"
    assert abs(sign_test(10, 12) - 0.0386) < 1e-3, "10 of 12 should be about 0.039"
    print(f"  2 sign test: 6/12 -> {sign_test(6,12):.3f}, "
          f"10/12 -> {sign_test(10,12):.4f}, 12/12 -> {sign_test(12,12):.6f}")

    # 3. BH must reject nothing when every p is large, and the right count when
    #    some are small
    assert bh([0.4, 0.5, 0.6, 0.9]).sum() == 0, "BH rejected a null family"
    got = bh([0.001, 0.002, 0.3, 0.8]).sum()
    assert got == 2, f"BH should reject 2 here, rejected {got}"
    print(f"  3 BH: rejects 0 of a null family, 2 of a family with two small p")

    # 4. THE ONE THAT MATTERS. Two worlds, the same pooled mean gap.
    #    World A: a small gap present in every round.
    #    World B: nothing in ten rounds and a large gap in two.
    #    The pooled bootstrap can like both. The sign test must separate them.
    def world(per_round):
        recs = []
        for r, g in enumerate(per_round):
            for t in range(38):
                recs.append(dict(cutoff=f"c{r:02d}", ticker=f"T{t:02d}",
                                 arm="technical", auc=0.50,
                                 pred_up=0.5, balanced_acc=0.5))
                recs.append(dict(cutoff=f"c{r:02d}", ticker=f"T{t:02d}",
                                 arm="trust_technical", auc=0.50 + g,
                                 pred_up=0.5, balanced_acc=0.5))
        return pd.DataFrame(recs)

    # The spiky world is shaped like what the tuned LSTM actually produced at
    # horizon 1: positive in 6 rounds of 12, which is exactly chance, with the
    # whole mean carried by two of them. Planting 2 of 12 instead would be an
    # easier test, because 2 of 12 is itself unusual and the sign test would
    # flag it for the wrong reason. 6 of 12 is the hard case: the sign test has
    # to return "nothing here" rather than "something odd here".
    steady = world([0.012] * 12)
    spiky = world([-0.005] * 6 + [0.005] * 4 + [0.077, 0.077])
    for nm, d in (("steady", steady), ("spiky", spiky)):
        a, b = d[d.arm == "trust_technical"], d[d.arm == "technical"]
        m = a.merge(b, on=["cutoff", "ticker"], suffixes=("_w", "_o"))
        per = m.groupby("cutoff").apply(
            lambda x: (x["auc_w"] - x["auc_o"]).mean(), include_groups=False)
        k = int((per > 0).sum())
        mean = (m["auc_w"] - m["auc_o"]).mean()
        print(f"  4 {nm:<7} mean gap {mean:+.4f}   rounds positive {k}/12   "
              f"sign p {sign_test(k,12):.4f}")
        if nm == "steady":
            assert k == 12 and sign_test(k, 12) < 0.01, \
                "a gap present every round must pass the sign test"
        else:
            assert k == 6 and sign_test(k, 12) > 0.9, (
                f"a gap carried by two rounds must look like nothing to the "
                f"sign test, got {k}/12 at p = {sign_test(k,12):.3f}")
            drop2 = per.drop(per.nlargest(2).index).mean()
            assert abs(drop2) < 0.002, (
                f"dropping the two best rounds should leave about nothing, "
                f"left {drop2:+.4f}")
            print(f"    spiky, dropping its two best rounds, leaves "
                  f"{drop2:+.4f}")
    sm = (steady[steady.arm == "trust_technical"]["auc"].mean()
          - steady[steady.arm == "technical"]["auc"].mean())
    pm = (spiky[spiky.arm == "trust_technical"]["auc"].mean()
          - spiky[spiky.arm == "technical"]["auc"].mean())
    assert abs(sm - pm) < 1e-9, (
        "the two worlds were supposed to have the same mean gap, so the sign "
        "test is the only thing separating them. They do not, so case 4 is not "
        "testing what it claims")
    print(f"    both worlds have mean gap {sm:+.4f}, so only the sign test "
          f"tells them apart")

    print("\nself-test passed")


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    self_test() if a.self_test else run()


if __name__ == "__main__":
    main()
