"""
h2_test.py

The formal test of H2: does trust weighting beat no weighting? (SCRUM-92)

Why a separate script
---------------------
signal_check.py shows each feature's AUC next to a chance band. That answers
"is this feature better than a coin flip". It does NOT answer "is this feature
better than that feature", which is what H2 actually claims.

Two AUCs measured on the same days are not independent. A feature can sit
outside the chance band while its lead over another feature is well inside the
noise. Comparing them needs a paired test, not two separate ones.

The test used here is a clustered bootstrap. Tickers are resampled with
replacement, 2,000 times, and the difference in AUC is recomputed each time.
Resampling whole tickers rather than individual days is deliberate: days within
one ticker are heavily correlated, and resampling days would pretend there are
far more independent observations than there are, which would make everything
look significant.

Data window is before 2020-01-01, round one's own training window, so nothing
here reaches into a test quarter of any round.

Features against features, and models against models
----------------------------------------------------
By default this script compares raw feature columns. That answers "is the
trust spread a better signal than the crowd average", which is H2 stated about
the data.

--predictions compares trained model outputs instead, which is H2 stated about
the pipeline, and it is what the Milestone 8 ablation needs. A summary AUC per
arm cannot be paired after the fact, because pairing needs both arms' answers
on the same days. So train_lstm.py --dump-predictions writes one row per
ticker per test day per arm, and this reads that file back.

The test itself does not change. Whole tickers are still the resampling unit,
which matters more here, not less: an arm's predictions across all twelve
rounds for one ticker are correlated through that ticker, so tickers stay the
independent unit and rounds do not multiply the evidence.

Arms are compared only on rows where both arms have a prediction. If one arm
skipped a ticker for too little training data and another did not, that
ticker's rows are dropped from the pair rather than compared against nothing,
and the number dropped is printed.

Usage:
    python h2_test.py               # the four H2 claims at 1 and 5 days
    python h2_test.py --horizons    # every horizon, to find where it switches on
    python h2_test.py --predictions artifacts/predictions.csv
    python h2_test.py --self-test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sequences import open_frame                      # noqa: E402
import signal_check                                           # noqa: E402
from signal_check import build, rank_auc                     # noqa: E402

WINDOW_END = "2020-01-01"

# The out of sample diagnostic. Declared exploratory: it is run after the test
# quarters have been seen, so it cannot change the H2 verdict and does not try
# to. It answers one question only, and both answers are useful:
#
#   Does the raw trust spread still carry signal in 2020 to 2022?
#
# The walk forward measured a MODEL's output on the test quarters. The training
# window measured a RAW COLUMN. Two things differ between +0.0235 and +0.0023,
# the period and the method, and that comparison cannot separate them. This
# measures the raw column on both periods, same code path, so only the period
# differs.
#
#   raw still around +0.02 out of sample  ->  the signal survived and the model
#                                             failed to use it. A modelling
#                                             problem, not an absent effect.
#   raw collapses too                     ->  the training window finding did
#                                             not generalise, which is the
#                                             pre-registered overfitting case.
#
# Either way H2 stays not supported. This decides what the thesis says about
# WHY, not about WHETHER.
OOS_START = "2020-01-01"
OOS_END = "2023-01-01"
OOS_HORIZONS = [1, 3]
SWEEP_HORIZONS = [1, 2, 3, 4, 5, 10]
N_BOOT = 2000
SEED = 20260906

# (label, feature, comparison feature) - each pair is one H2 style claim
PAIRS = [
    ("high trust only  vs  unweighted",      "signal_top",     "signal_unweighted"),
    ("sharpened        vs  unweighted",      "signal_exp",     "signal_unweighted"),
    ("high minus low   vs  unweighted",      "spread_top_bot", "signal_unweighted"),
    ("high minus low   vs  high trust only", "spread_top_bot", "signal_top"),
]

# (label, arm, comparison arm) for --predictions. The first line is H2 itself
# stated about the pipeline. The rest say whether each component earns its
# place, which is what the ablation is for.
ARM_PAIRS = [
    ("trust            vs  sentiment", "trust",           "sentiment"),
    ("trust+technical  vs  technical", "trust_technical", "technical"),
    ("trust+technical  vs  sentiment", "trust_technical", "sentiment"),
    ("sentiment        vs  technical", "sentiment",       "technical"),
]


def paired_boot(df, a, b, horizon, n_boot=N_BOOT, seed=SEED, target_col=None):
    """Bootstrap the AUC difference between two columns, resampling tickers.

    a and b are feature columns by default, or arm prediction columns when
    called from the --predictions path. target_col overrides the horizon based
    target name for that case, where the truth is already one column.
    """
    col = target_col or f"up_{horizon}"
    groups = [g for _, g in df.groupby("ticker", sort=True)
              if g[col].notna().sum() > 30]
    rng = np.random.default_rng(seed)
    k = len(groups)

    def auc_of(feat, sample):
        x = np.concatenate([g[feat].to_numpy() for g in sample])
        y = np.concatenate([g[col].to_numpy() for g in sample])
        ok = np.isfinite(y)
        return rank_auc(x[ok], y[ok].astype(int))

    point = auc_of(a, groups) - auc_of(b, groups)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = [groups[j] for j in rng.integers(0, k, k)]
        diffs[i] = auc_of(a, pick) - auc_of(b, pick)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two sided p, how often the resampled difference crosses zero
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return point, lo, hi, p, k


def window(frame, start, end):
    """Raw feature rows for one date window.

    build() cuts at end and only then looks forward, so a row near the end of
    the window is dropped rather than labelled from beyond it. Filtering the
    start afterwards is therefore safe: rows before start still served as
    history and every surviving row keeps a label earned inside the window.
    """
    df = build(frame, end)
    if start:
        df = df[df["date"] >= start].reset_index(drop=True)
    return df


def out_of_sample(frame, n_boot):
    """The raw trust spread, measured on the training window and the test
    quarters, same code path, so only the period differs."""
    print("=" * 78)
    print("EXPLORATORY DIAGNOSTIC, NOT A REGISTERED RESULT")
    print("=" * 78)
    print("Run after the test quarters were scored, so it is post hoc by")
    print("construction and is reported as exploratory. It cannot change the")
    print("H2 verdict, which is not supported at one day and not supported at")
    print("three days. It only separates two explanations for that verdict.")
    print()
    print(f"clustered bootstrap, {n_boot:,} resamples of whole tickers")
    print("both rows measure the same raw columns, no model involved\n")

    panels = [("training  (pre 2020)", None, WINDOW_END),
              ("test quarters       ", OOS_START, OOS_END)]

    frames = {}
    for label, start, end in panels:
        df = window(frame, start, end)
        if df.empty:
            sys.exit(f"no rows in the {label.strip()} window")
        frames[label] = df

    for h in OOS_HORIZONS:
        print(f"--- {h} day horizon " + "-" * 50)
        print(f"{'window':<22}{'unweighted':>12}{'spread':>9}{'gap':>9}"
              f"{'95% interval':>22}{'p':>8}{'rows':>9}   verdict")
        for label, _, _ in panels:
            d = frames[label]
            ok = d[f"up_{h}"].notna()
            d = d.loc[ok]
            u = rank_auc(d["signal_unweighted"], d[f"up_{h}"])
            t = rank_auc(d["spread_top_bot"], d[f"up_{h}"])
            gap, lo, hi, p, k = paired_boot(d, "spread_top_bot",
                                            "signal_unweighted", h,
                                            n_boot=n_boot)
            v = "not proven" if lo <= 0 <= hi else "SIGNIFICANT"
            print(f"{label:<22}{u:>12.4f}{t:>9.4f}{gap:>+9.4f}   "
                  f"[{lo:>+7.4f}, {hi:>+7.4f}]{p:>8.3f}{len(d):>9,}   {v}")
        print()

    print("How to read it, decided before the numbers were seen:")
    print("  the test row holds up   ->  the raw signal survived and the")
    print("                              trained model failed to use it")
    print("  the test row collapses  ->  the training finding did not")
    print("                              generalise, the pre-registered")
    print("                              overfitting case")
    print()
    print("Only horizons 1 and 3 are shown. Those are the two the")
    print("pre-registration covers. It forbids trying further horizons after a")
    print("three day failure, so 5 and 10 are deliberately absent here even")
    print("though the training sweep scored them higher.")


def load_predictions(path):
    """Read train_lstm.py --dump-predictions output into one row per
    ticker-day with one column per arm."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} not found. Produce it with:\n"
                 f"    python train_lstm.py --rounds all --dump-predictions")
    df = pd.read_csv(path, dtype={"date": str})
    need = {"ticker", "date", "cutoff", "arm", "prob", "y_true"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"{path} is missing column(s): {', '.join(sorted(missing))}")

    if df["permuted"].astype(int).any():
        sys.exit("this prediction file contains permuted label runs. "
                 "The permutation control is a noise floor, not something to "
                 "run H2 against. Regenerate without --permute.")

    key = ["ticker", "date", "cutoff"]
    # every arm must agree about the truth on a given ticker-day, or the file
    # was stitched together from runs that do not belong in one comparison
    agree = df.groupby(key)["y_true"].nunique()
    if (agree > 1).any():
        bad = agree[agree > 1]
        sys.exit(f"{len(bad)} ticker-days where arms disagree about y_true. "
                 f"First: {bad.index[0]}. The file mixes incompatible runs.")

    if "horizon" in df.columns and df["horizon"].nunique() > 1:
        got = sorted(df["horizon"].unique())
        sys.exit(f"this file mixes horizons {got}. One day and three day "
                 f"answers are different questions and cannot be pooled into "
                 f"one comparison. Run each horizon into its own file.")

    dup = df.duplicated(subset=key + ["arm"]).sum()
    if dup:
        sys.exit(f"{dup} duplicate ticker-day-arm rows in {path.name}. "
                 f"The file was appended to rather than overwritten.")

    wide = df.pivot(index=key, columns="arm", values="prob")
    truth = df.groupby(key)["y_true"].first()
    out = wide.join(truth).reset_index()
    out.columns.name = None
    arms = [c for c in wide.columns]
    return out, arms


def report_predictions(df, arms):
    print(f"clustered bootstrap, {N_BOOT:,} resamples of whole tickers\n")
    rounds = df["cutoff"].nunique()
    print(f"{len(df):,} ticker-days, {df['ticker'].nunique()} tickers, "
          f"{rounds} round(s), arms: {', '.join(arms)}")
    print("resampling unit is the ticker, not the ticker-round, so twelve "
          "rounds do not\nmultiply the evidence for one ticker\n")

    print(f"{'claim':<34}{'AUC gap':>10}{'95% interval':>22}{'p':>9}"
          f"{'rows':>9}   verdict")
    any_run = False
    for label, a, b in ARM_PAIRS:
        if a not in arms or b not in arms:
            print(f"{label:<34}{'not in this file':>50}")
            continue
        pair = df.dropna(subset=[a, b])
        dropped = len(df) - len(pair)
        d, lo, hi, p, k = paired_boot(pair, a, b, None, target_col="y_true")
        v = "not proven" if lo <= 0 <= hi else "SIGNIFICANT"
        print(f"{label:<34}{d:>+10.4f}   [{lo:>+7.4f}, {hi:>+7.4f}]"
              f"{p:>9.3f}{len(pair):>9,}   {v}")
        if dropped:
            print(f"{'':<34}{dropped:,} row(s) dropped, one arm had no "
                  f"prediction there")
        any_run = True
    if not any_run:
        sys.exit("none of the declared arm pairs are present in this file")
    print("\nAn interval that contains zero means the two arms cannot be told "
          "apart on\nthis data, however good each one looks on its own.")


def sweep(df):
    """At which horizon does trust weighting provably beat the plain average?

    The chance band in signal_check answers "better than a coin flip". This
    answers "better than not weighting at all", which is what H2 claims, and it
    answers it at every horizon so the switch on point is visible rather than
    asserted.
    """
    print(f"clustered bootstrap, {N_BOOT:,} resamples of whole tickers, "
          f"data before {WINDOW_END}\n")
    print(f"{'horizon':<9}{'plain avg':>11}{'high-low':>10}{'gap':>9}"
          f"{'95% interval':>22}{'p':>8}   verdict")
    for h in SWEEP_HORIZONS:
        ok = df[f"up_{h}"].notna()
        u = rank_auc(df.loc[ok, "signal_unweighted"], df.loc[ok, f"up_{h}"])
        t = rank_auc(df.loc[ok, "spread_top_bot"], df.loc[ok, f"up_{h}"])
        d, lo, hi, p, k = paired_boot(df, "spread_top_bot",
                                      "signal_unweighted", h)
        v = "not proven" if lo <= 0 <= hi else "SIGNIFICANT"
        print(f"{h:>4} day {u:>11.4f}{t:>10.4f}{d:>+9.4f}   "
              f"[{lo:>+7.4f}, {hi:>+7.4f}]{p:>8.3f}   {v}")
    print("\nRead the two AUC columns, not only the gap. The trust spread barely\n"
          "moves across horizons. The plain average is what decays, and sinks\n"
          "below chance from two days out. The gap opens because the unweighted\n"
          "signal dies, not because the trust signal strengthens.")


def report(df):
    print(f"clustered bootstrap, {N_BOOT:,} resamples of whole tickers, "
          f"data before {WINDOW_END}\n")
    for horizon in (1, 5):
        print(f"--- {horizon} day horizon " + "-" * 46)
        print(f"{'claim':<38}{'AUC gap':>10}{'95% interval':>22}{'p':>9}")
        for label, a, b in PAIRS:
            d, lo, hi, p, k = paired_boot(df, a, b, horizon)
            verdict = "" if lo <= 0 <= hi else "   SIGNIFICANT"
            print(f"{label:<38}{d:>+10.4f}   [{lo:>+7.4f}, {hi:>+7.4f}]"
                  f"{p:>9.3f}{verdict}")
        print()
    print("An interval that contains zero means the two features cannot be "
          "told apart\non this data, however good each looks on its own.")


def self_test_predictions():
    """The prediction path, on synthetic arms. Needs no database."""
    rng = np.random.default_rng(0)
    rows = []
    for t in [f"TK{i:02d}" for i in range(12)]:
        for r, cut in enumerate(["2021-01-01", "2021-04-01"]):
            for d in range(25):
                y = int(rng.integers(0, 2))
                date = f"2021-{1 + 3*r:02d}-{1 + d:02d}"
                # "good" leans the right way, "noise" does not, "copy" is
                # "good" again under another name
                good = 0.5 + (0.25 if y else -0.25) + rng.normal(0, 0.12)
                for arm, prob in (("trust", good), ("sentiment", rng.random()),
                                  ("technical", good)):
                    rows.append(dict(ticker=t, date=date, cutoff=cut, arm=arm,
                                     prob=prob, y_true=y, permuted=0))
    df = pd.DataFrame(rows)
    key = ["ticker", "date", "cutoff"]
    wide = df.pivot(index=key, columns="arm", values="prob")
    wide = wide.join(df.groupby(key)["y_true"].first()).reset_index()
    wide.columns.name = None

    # an arm against a copy of itself must be exactly zero
    d, lo, hi, p, k = paired_boot(wide, "trust", "technical", None,
                                  n_boot=50, target_col="y_true")
    assert d == 0 and lo == 0 and hi == 0, "an arm differs from its own copy"
    # a real difference must be found, and in the right direction
    d, lo, hi, p, k = paired_boot(wide, "trust", "sentiment", None,
                                  n_boot=200, target_col="y_true")
    assert d > 0.1 and lo > 0, f"planted arm difference not detected ({d})"
    # and it must be symmetric
    d2, lo2, hi2, _, _ = paired_boot(wide, "sentiment", "trust", None,
                                     n_boot=200, target_col="y_true")
    assert abs(d2 + d) < 1e-9, "the comparison is not symmetric"
    print(f"prediction path self-test passed: zero against a copy, detects a "
          f"planted arm difference ({d:+.3f}, interval starts {lo:+.3f}), "
          f"symmetric, {k} tickers resampled")


def self_test(df):
    # a feature against itself must give exactly zero difference, always
    d, lo, hi, p, k = paired_boot(df, "signal_top", "signal_top", 1, n_boot=50)
    assert d == 0 and lo == 0 and hi == 0, "a feature differs from itself"
    # a perfect feature must beat a real one by a wide, significant margin
    df = df.copy()
    df["cheat"] = df["up_1"].fillna(0.5)
    d, lo, hi, p, k = paired_boot(df, "cheat", "signal_top", 1, n_boot=100)
    assert d > 0.4 and lo > 0, f"the test cannot detect a real difference ({d})"
    assert (df["date"] < WINDOW_END).all(), "window reaches past the bound"
    print(f"self-test passed: zero difference against itself, detects a planted "
          f"one ({d:+.3f}, interval starts {lo:+.3f}), {k} tickers resampled")
    self_test_predictions()


def main():
    ap = argparse.ArgumentParser(description="paired test of H2")
    ap.add_argument("--horizons", action="store_true",
                    help="sweep every horizon to find where H2 switches on")
    ap.add_argument("--predictions", metavar="PATH",
                    help="compare trained arms instead of raw features, "
                         "reading train_lstm.py --dump-predictions output")
    ap.add_argument("--out-of-sample", action="store_true",
                    help="exploratory: measure the raw trust spread on the "
                         "test quarters as well as the training window, to "
                         "separate an absent signal from a failed model")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--self-test-predictions", action="store_true",
                    help="only the prediction path, which needs no database")
    args = ap.parse_args()

    # this path deliberately touches neither the database nor the extract, so
    # it runs on a machine that has only the prediction file
    if args.self_test_predictions:
        self_test_predictions()
        return
    if args.predictions:
        preds, arms = load_predictions(args.predictions)
        report_predictions(preds, arms)
        return

    if args.out_of_sample:
        out_of_sample(open_frame(), args.boot)
        return

    if args.horizons:
        signal_check.HORIZONS = SWEEP_HORIZONS
    df = build(open_frame(), WINDOW_END)
    if args.self_test:
        self_test(df)
    elif args.horizons:
        sweep(df)
    else:
        report(df)


if __name__ == "__main__":
    main()
