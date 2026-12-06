"""
lstm_tune.py

Fix the LSTM class collapse, on the training window, without spending any of
the held out test quarters.

The problem
-----------
About a third of LSTM fits predict a single class for every day in the test
quarter. Measured across every file on record:

    M8 logistic, 12 cutoffs, 1,764 runs      0.9% one sided
    M7 LSTM sweep, 4 cutoffs, 1,768 runs    33.4% one sided
    M8 LSTM, 1 cutoff, 136 runs             39.7% one sided

A model that never changes its mind is not a weak result, it is a failed fit.
Repairing it is engineering, and it can be done entirely on data that was
already used for tuning.

The diagnosis, which is not really about architecture
-------------------------------------------------------
Two things in the registered setup combine badly.

1. The loss is `BCEWithLogitsLoss()` with no class weighting, and the up rate
   runs around 57%. So "always predict up" is a cheap local minimum.

2. Early stopping keeps the epoch with the lowest validation LOSS. A collapsed
   model has a perfectly respectable BCE loss. So the selection rule can
   actively PREFER the degenerate epoch over a better one.

Capacity makes it easier to fall in: 2x64 is about 51,800 parameters against
roughly 400 training windows per ticker.

So the sweep varies four things: class weighting, what the early stopping rule
selects on, hidden width and depth.

WHAT THIS DOES NOT DO, which is the point
-------------------------------------------
It never looks at a test quarter. Every configuration is scored on the
VALIDATION slice, which `date_split` takes from the tail of the TRAINING data.
Round 1 is used, whose cutoff is 2020-01-01, so its training and validation
data are entirely pre-2020: the tuning window, by design, already spent.

`fit_predict` returns test predictions too. This script ignores them. That is
enforced below rather than promised.

THE DECISION RULE, FIXED BEFORE THE SWEEP RUNS
------------------------------------------------
1. Discard any configuration whose validation collapse rate is above 10%.
2. Among those left, take the highest validation balanced accuracy.
3. Ties beyond 0.002 balanced accuracy go to the SMALLER model, because fewer
   parameters on 400 windows is the safer choice and because the registered
   design already prefers the simpler model.
4. Every configuration tried is printed and written to CSV. There is no flag
   to report a single one.

If no configuration clears rule 1, that is the finding and is reported: the
collapse is not fixable by these knobs, and the LSTM arm is reported as
collapsed with the rate stated.

Then the chosen configuration is declared in writing, and only then is it run
across all twelve rounds, once.

Usage:
    python lstm_tune.py --self-test
    python lstm_tune.py
    python lstm_tune.py --arms technical,trust      # fewer arms, faster
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lstm as T                                           # noqa: E402
from build_sequences import build_round                          # noqa: E402
from aggregate import CUTOFFS                                    # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "lstm_tune.csv"

COLLAPSE_CEILING = 0.10
TIE_BAND = 0.002

# (label, hidden, layers, pos_weight, select_on)
GRID = [
    ("registered 2x64, loss",        64, 2, "none", "loss"),
    ("2x64, balanced loss",          64, 2, "auto", "loss"),
    ("2x64, select on balacc",       64, 2, "none", "balacc"),
    ("2x64, balanced + balacc",      64, 2, "auto", "balacc"),
    ("1x32, balanced + balacc",      32, 1, "auto", "balacc"),
    ("1x16, balanced + balacc",      16, 1, "auto", "balacc"),
    ("1x16, balanced, loss",         16, 1, "auto", "loss"),
    ("1x32, select on auc",          32, 1, "auto", "auc"),
]


def one_sided(p):
    """A model that said the same thing every day."""
    return bool(np.all(p >= 0.5) or np.all(p < 0.5))


# The keys this file reads out of a round. Checked against the real
# build_round in the self-test, because a hand-made fixture cannot catch a
# wrong key name: it just supplies whatever name the code asks for. An earlier
# version read "ticker_id", the fixture provided "ticker_id", the self-test
# passed, and the real run failed immediately with KeyError.
ROUND_KEYS = ("tid", "idx_train", "idx_test")


def evaluate(frame, device, arms, label, hidden, layers, pw, sel, seed):
    """One configuration, scored on VALIDATION only, across round 1's tickers."""
    T.HIDDEN, T.LAYERS = hidden, layers
    T.POS_WEIGHT, T.SELECT_ON = pw, sel
    T.MODEL, T.FEATURE_SET, T.FORM = "lstm", "pruned", "window"

    rnd = build_round(frame, CUTOFFS[0])
    tid = rnd["tid"]
    rows = []
    for arm in arms:
        for t in np.unique(tid[rnd["idx_train"]]):
            tr = rnd["idx_train"][tid[rnd["idx_train"]] == t]
            te = rnd["idx_test"][tid[rnd["idx_test"]] == t]
            if len(tr) < T.MIN_TRAIN or len(te) < T.MIN_TEST:
                continue
            _, _, info = T.fit_predict(rnd, arm, device, tr, te, seed,
                                       False, T.EPOCHS)
            vp, vy = info["val_pred"], info["val_y"]
            if len(np.unique(vy)) < 2:
                continue              # validation slice has one class, unscorable
            m = T.metrics(vy, vp)
            rows.append(dict(config=label, arm=arm, ticker=int(t),
                             collapsed=one_sided(vp),
                             val_auc=m["auc"], val_balacc=m["balanced_acc"],
                             n_params=info["n_params"]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arms", default="technical,sentiment,trust,trust_technical")
    ap.add_argument("--seed", type=int, default=T.SEED)
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    arms = [x.strip() for x in a.arms.split(",")]
    device = T.pick_device("auto")
    frame = T.open_frame(T.DEFAULT_MIN_CALLS, 1)

    print(f"tuning on ROUND 1 ONLY, cutoff {CUTOFFS[0]}. Training and "
          f"validation are both pre-2020.")
    print(f"scored on the VALIDATION slice. Test quarters are not touched.\n")
    print(f"arms: {arms}\n")

    allr = []
    print(f"  {'configuration':<28}{'collapse':>10}{'val balacc':>12}"
          f"{'val auc':>10}{'params':>9}{'secs':>7}")
    for label, h, l, pw, sel in GRID:
        t0 = time.time()
        df = evaluate(frame, device, arms, label, h, l, pw, sel, a.seed)
        if df.empty:
            print(f"  {label:<28}{'no scorable models':>40}")
            continue
        c = df["collapsed"].mean()
        ba = df["val_balacc"].mean()
        au = df["val_auc"].mean()
        npar = int(df["n_params"].iloc[0])
        print(f"  {label:<28}{c:>10.1%}{ba:>12.4f}{au:>10.4f}{npar:>9,}"
              f"{time.time()-t0:>7.0f}")
        allr.append(df)

    R = pd.concat(allr, ignore_index=True)
    ART.mkdir(exist_ok=True)
    R.to_csv(OUT, index=False)

    agg = (R.groupby("config")
           .agg(collapse=("collapsed", "mean"),
                val_balacc=("val_balacc", "mean"),
                val_auc=("val_auc", "mean"),
                n_params=("n_params", "first"),
                models=("ticker", "size"))
           .reindex([g[0] for g in GRID]).dropna())

    print(f"\n{'=' * 78}")
    print("DECISION, by the rule fixed before the sweep ran")
    print(f"{'=' * 78}")
    ok = agg[agg["collapse"] <= COLLAPSE_CEILING]
    if ok.empty:
        print(f"  NO configuration gets the collapse rate to "
              f"{COLLAPSE_CEILING:.0%} or below.")
        print(f"  Best achieved: {agg['collapse'].min():.1%} "
              f"({agg['collapse'].idxmin()}).")
        print("  This is the result. The collapse is not fixable with these")
        print("  knobs, and the LSTM arm is reported as collapsed with the "
              "rate stated.")
    else:
        best = ok["val_balacc"].max()
        near = ok[ok["val_balacc"] >= best - TIE_BAND]
        pick = near.sort_values("n_params").index[0]
        print(f"  {len(ok)} of {len(agg)} configurations clear the "
              f"{COLLAPSE_CEILING:.0%} collapse ceiling.")
        if len(near) > 1:
            print(f"  {len(near)} are within {TIE_BAND} balanced accuracy of "
                  f"the best, so the smallest wins.")
        print(f"\n  CHOSEN: {pick}")
        print(f"    collapse {agg.loc[pick,'collapse']:.1%}, "
              f"val balanced accuracy {agg.loc[pick,'val_balacc']:.4f}, "
              f"{int(agg.loc[pick,'n_params']):,} parameters")
        print(f"\n  Declare this in writing BEFORE running the test quarters.")
        print(f"  Then run it once, at both horizons.")

    print(f"\nwrote {OUT}  ({len(R):,} model fits, all configurations kept)")


def self_test():
    """Two things have to hold, and the second one is the safety property."""
    # ---- 1: the collapse detector
    print("   one_sided detector")
    assert one_sided(np.full(50, 0.8)), "missed an all-up model"
    assert one_sided(np.full(50, 0.2)), "missed an all-down model"
    assert not one_sided(np.linspace(0.1, 0.9, 50)), \
        "flagged a model that varies"
    assert one_sided(np.array([0.5, 0.7, 0.99])), \
        "0.5 and above is 'up', so this is one sided"
    print("     PASS")

    # ---- 1b: the keys this file reads must actually exist on a real round.
    print("\n   round-dictionary contract, against the real build_sequences")
    import inspect
    src = inspect.getsource(__import__("build_sequences").build_round)
    for k in ROUND_KEYS:
        assert f'"{k}"' in src, (
            f'build_round does not return a key named "{k}". This file reads '
            f'it, so the real run would die with KeyError.')
    print(f"     {', '.join(ROUND_KEYS)} all present")
    print("     PASS")

    # ---- 2: THE SAFETY PROPERTY. evaluate() must never read test predictions.
    # fit_predict returns (test_pred, test_y, info). Hand back a poisoned test
    # prediction that would break any arithmetic touching it. If the sweep
    # still completes, it genuinely never looked.
    print("\n   test quarters are untouched: poisoning the test predictions")
    rng = np.random.default_rng(0)
    calls = {"n": 0}

    def fake_fit(rnd, arm, device, tr, te, seed, permute, epochs):
        calls["n"] += 1
        vy = (rng.random(40) < 0.5).astype(float)
        vp = rng.random(40)
        poison = np.full(len(te), np.nan)      # any use of this yields nan
        return poison, poison, dict(val_pred=vp, val_y=vy, n_params=1234)

    # Patch THIS module's globals directly. Importing lstm_tune by name here
    # would create a second module object, because the running script is
    # __main__, and patching that copy would leave the real one untouched.
    G = globals()
    real_fit, real_build = T.fit_predict, G["build_round"]
    T.fit_predict = fake_fit
    # Tickers must INTERLEAVE, so that both the train slice and the test slice
    # contain every ticker. Blocking them (repeat) put all the test rows on one
    # ticker and every model was skipped, which made the probe vacuous.
    G["build_round"] = lambda frame, cutoff, **kw: dict(
        tid=np.tile(np.arange(3), 200),
        idx_train=np.arange(450), idx_test=np.arange(450, 600))
    try:
        df = evaluate(None, "cpu", ["technical"], "probe", 16, 1, "auto",
                      "balacc", 1)
        assert len(df) > 0, "the probe produced no rows"
        assert df["val_auc"].notna().all(), \
            "a nan reached the results, so a TEST prediction was used"
        assert df["val_balacc"].notna().all(), \
            "a nan reached the results, so a TEST prediction was used"
        print(f"     {calls['n']} fits ran, {len(df)} scored, no nan reached "
              f"the output")
        print("     PASS: scoring uses validation only")
    finally:
        T.fit_predict = real_fit
        G["build_round"] = real_build

    # ---- 3: the decision rule picks the smaller model on a tie
    print("\n   decision rule")
    agg = pd.DataFrame(
        dict(collapse=[0.40, 0.05, 0.04],
             val_balacc=[0.60, 0.5210, 0.5200],
             n_params=[51777, 51777, 3000]),
        index=["big collapsed", "big clean", "small clean"])
    ok = agg[agg["collapse"] <= COLLAPSE_CEILING]
    best = ok["val_balacc"].max()
    near = ok[ok["val_balacc"] >= best - TIE_BAND]
    pick = near.sort_values("n_params").index[0]
    assert pick == "small clean", f"rule picked {pick}"
    print("     PASS: a collapsed config is excluded even with the best score,")
    print("     and a near tie goes to the smaller model")

    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
