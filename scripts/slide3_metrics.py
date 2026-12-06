"""
slide3_metrics.py   (version 2)

Pull accuracy, balanced accuracy, MCC, Brier and F1 for the three cells on the
horizon slide: the pooled logistic crowd_only arm at 1, 3 and 20 days.

Nothing is re-trained. Every number here is already recorded, either per run in
the lstm_runs_* files or per row in the predictions files.

WHY VERSION 2
Version 1 pooled every row from all twelve rounds into one ranking and got
0.4885 at three days and 0.4883 at twenty, against the recorded 0.5011 and
0.5472. That was the script being wrong, not the data. Each round refits the
model, so each round's probabilities sit on their own scale. Ranking them
together compares scores that were never comparable, and the damage grows with
horizon, which is exactly the pattern we saw.

The recorded numbers are computed WITHIN each round and then averaged over the
twelve rounds. This version does that, reports every round so the "rounds above
0.500" count can be checked too, and keeps the pooled figure only as a labelled
diagnostic.

Usage:
    python scripts/slide3_metrics.py --self-test
    python scripts/slide3_metrics.py
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

# ----------------------------------------------------------------- config

ARM = "crowd_only"
MODEL = "logistic"

RUN_FILES = {
    1:  ["lstm_runs_logpool.csv"],
    3:  ["lstm_runs_h3_logpool.csv"],
    20: ["lstm_runs_h20_logpool.csv"],
}
PRED_FILES = {
    1:  ["predictions_logpool.csv", "predictions.csv"],
    3:  ["predictions_h3_logpool.csv"],
    20: ["predictions_h20_logpool.csv"],
}

# what is already on the slide. Two independent checks, not one.
RECORDED_AUC = {1: 0.5025, 3: 0.5011, 20: 0.5472}
RECORDED_ROUNDS_ABOVE = {1: 7, 3: 4, 20: 11}
AUC_TOL = 0.0015


# ----------------------------------------------------------------- metrics

def auc_from_scores(score, y):
    """AUC as the Mann-Whitney statistic, average ranks for ties.

    nan when one class is absent, which happens in round-quarters where the
    stock rose at every window.
    """
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(score) & np.isfinite(y)
    score, y = score[ok], y[ok]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def threshold_metrics(prob, y, thresh=0.5):
    prob = np.asarray(prob, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(prob) & np.isfinite(y)
    prob, y = prob[ok], y[ok]
    if len(y) == 0:
        return {k: float("nan") for k in
                ("accuracy", "balanced_acc", "mcc", "precision", "recall",
                 "f1", "pred_up_rate", "base_rate", "majority_baseline")}
    pred = (prob >= thresh).astype(float)
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())

    acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    tpr = tp / max(tp + fn, 1.0)
    tnr = tn / max(tn + fp, 1.0)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / den) if den > 0 else 0.0
    prec = tp / max(tp + fp, 1.0)
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0
    base = float(y.mean())
    return dict(accuracy=acc, balanced_acc=0.5 * (tpr + tnr), mcc=mcc,
                precision=prec, recall=tpr, f1=f1,
                pred_up_rate=float(pred.mean()), base_rate=base,
                majority_baseline=max(base, 1 - base))


def brier(prob, y):
    prob = np.asarray(prob, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(prob) & np.isfinite(y)
    return float(np.mean((prob[ok] - y[ok]) ** 2)) if ok.any() else float("nan")


def always_up_f1(y):
    """F1 for a model that predicts up every single day. Reported on purpose."""
    base = float(np.nanmean(np.asarray(y, dtype=float)))
    return (2 * base * 1.0 / (base + 1.0)) if (base + 1.0) > 0 else 0.0


def round_column(df):
    for c in ("cutoff", "round", "fold"):
        if c in df.columns:
            return c
    return None


# ----------------------------------------------------------------- loading

def find_file(artifacts, candidates):
    for name in candidates:
        path = os.path.join(artifacts, name)
        if os.path.exists(path):
            return path
    return None


def narrow(df, label):
    """Filter to our arm and model, and SAY SO when a column is absent."""
    notes = []
    for col, val in (("arm", ARM), ("model", MODEL)):
        if col in df.columns:
            before = len(df)
            df = df[df[col] == val]
            notes.append(f"{col}={val}: {before} -> {len(df)}")
        else:
            notes.append(f"NO '{col}' COLUMN in {label}, so no filter applied")
    if "permuted" in df.columns:
        before = len(df)
        df = df[~df["permuted"].astype(str).str.lower().isin(["true", "1"])]
        notes.append(f"dropped permuted: {before} -> {len(df)}")
    else:
        notes.append(f"no 'permuted' column in {label}")
    return df, notes


# ----------------------------------------------------------------- report

def run(artifacts, out_path, verbose):
    rows = []
    print(f"\nReading from {os.path.abspath(artifacts)}\n")

    for h in (1, 3, 20):
        row = dict(horizon=h)

        # ---- per-run file: gives accuracy etc. already recorded ----
        run_path = find_file(artifacts, RUN_FILES[h])
        if run_path is None:
            hits = glob.glob(os.path.join(artifacts, "lstm_runs*logpool*.csv"))
            print(f"h{h:<3} run file not found. Tried {RUN_FILES[h]}. "
                  f"Present: {[os.path.basename(x) for x in hits]}\n")
        else:
            runs = pd.read_csv(run_path)
            runs, notes = narrow(runs, os.path.basename(run_path))
            if verbose:
                for n in notes:
                    print(f"h{h:<3} runs   {n}")
            rc = round_column(runs)
            if len(runs) and rc:
                by_round = runs.groupby(rc)
                row.update(
                    run_source=os.path.basename(run_path),
                    n_runs=len(runs),
                    n_rounds=runs[rc].nunique(),
                    auc_runfile_mean_of_rounds=by_round["auc"].mean().mean(),
                    accuracy=by_round["accuracy"].mean().mean(),
                    majority_baseline=by_round["baseline"].mean().mean(),
                    balanced_acc=by_round["balanced_acc"].mean().mean(),
                    mcc=by_round["mcc"].mean().mean(),
                )
                row["accuracy_vs_baseline"] = row["accuracy"] - row["majority_baseline"]

        # ---- per-row predictions: the round-wise AUC, and Brier / F1 ----
        pred_path = find_file(artifacts, PRED_FILES[h])
        if pred_path is None:
            print(f"h{h:<3} no prediction file. Tried {PRED_FILES[h]}. "
                  f"Brier and F1 will be blank.\n")
        else:
            pred = pd.read_csv(pred_path)
            if "horizon" in pred.columns:
                before = len(pred)
                pred = pred[pred["horizon"] == h]
                if verbose:
                    print(f"h{h:<3} preds  horizon=={h}: {before} -> {len(pred)}")
            pred, notes = narrow(pred, os.path.basename(pred_path))
            if verbose:
                for n in notes:
                    print(f"h{h:<3} preds  {n}")

            if len(pred) and {"prob", "y_true"} <= set(pred.columns):
                rc = round_column(pred)
                p_all, y_all = pred["prob"].to_numpy(), pred["y_true"].to_numpy()

                if rc:
                    aucs, accs, f1s = [], [], []
                    for _, g in pred.groupby(rc):
                        a = auc_from_scores(g["prob"], g["y_true"])
                        if np.isfinite(a):
                            aucs.append(a)
                        tm = threshold_metrics(g["prob"], g["y_true"])
                        accs.append(tm["accuracy"])
                        f1s.append(tm["f1"])
                    aucs = np.array(aucs)
                    row.update(
                        pred_source=os.path.basename(pred_path),
                        n_rows=len(pred),
                        n_rounds_pred=pred[rc].nunique(),
                        auc_mean_of_rounds=float(aucs.mean()) if aucs.size else float("nan"),
                        rounds_above_half=int((aucs > 0.5).sum()),
                        rounds_measured=int(aucs.size),
                        accuracy_rounds=float(np.mean(accs)),
                        f1_rounds=float(np.mean(f1s)),
                    )
                    if verbose:
                        print(f"h{h:<3} per-round AUC: " +
                              " ".join(f"{a:.4f}" for a in aucs))

                tm = threshold_metrics(p_all, y_all)
                b = brier(p_all, y_all)
                b_base = brier(np.full(len(y_all), float(np.nanmean(y_all))), y_all)
                row.update(
                    auc_pooled_diagnostic=auc_from_scores(p_all, y_all),
                    brier=b,
                    brier_skill=1 - b / b_base if b_base > 0 else float("nan"),
                    f1=tm["f1"],
                    f1_if_always_up=always_up_f1(y_all),
                    base_rate=tm["base_rate"],
                    pred_up_rate=tm["pred_up_rate"],
                )
        rows.append(row)
        if verbose:
            print()

    res = pd.DataFrame(rows)

    # ---- the control check. Two of them. ----
    print("CONTROL CHECK 1, AUC against the slide")
    print("-" * 72)
    ok = True
    for _, r in res.iterrows():
        h = int(r["horizon"])
        for label, col in (("mean of rounds, from predictions", "auc_mean_of_rounds"),
                           ("mean of rounds, from run file  ", "auc_runfile_mean_of_rounds"),
                           ("pooled across rounds (WRONG)   ", "auc_pooled_diagnostic")):
            v = r.get(col, np.nan)
            if not np.isfinite(v):
                continue
            d = abs(v - RECORDED_AUC[h])
            mark = "OK  " if d <= AUC_TOL else "    "
            print(f"  {mark} h{h:<3} {label}  {v:.4f}   slide {RECORDED_AUC[h]:.4f}   diff {d:.4f}")
        print()

    print("CONTROL CHECK 2, rounds above 0.500")
    print("-" * 72)
    for _, r in res.iterrows():
        h = int(r["horizon"])
        got = r.get("rounds_above_half", np.nan)
        if np.isfinite(got):
            want = RECORDED_ROUNDS_ABOVE[h]
            mark = "OK  " if int(got) == want else "FAIL"
            print(f"  {mark} h{h:<3} {int(got)} of {int(r['rounds_measured'])} "
                  f"above 0.500, slide says {want} of 12")
            if int(got) != want:
                ok = False
    print()

    print("If a 'mean of rounds' line is OK on both checks, that is the")
    print("aggregation the slide uses, and the metrics below are computed the")
    print("same way. If none of them match, stop and tell me before using any")
    print("of this.\n")

    # ---- the table ----
    print("FOR THE SLIDE")
    print("-" * 72)
    print(f"{'':<30}" + "".join(f"{('h' + str(int(h))):>13}" for h in res["horizon"]))

    def line(label, col, fmt="{:.4f}"):
        vals = []
        for _, r in res.iterrows():
            v = r.get(col, np.nan)
            vals.append(fmt.format(v) if np.isfinite(v) else "n/a")
        print(f"{label:<30}" + "".join(f"{v:>13}" for v in vals))

    line("AUC (mean of rounds)", "auc_mean_of_rounds")
    line("Accuracy", "accuracy")
    line("Majority baseline", "majority_baseline")
    line("Accuracy minus baseline", "accuracy_vs_baseline", "{:+.4f}")
    line("Balanced accuracy", "balanced_acc")
    line("MCC", "mcc")
    line("Brier score", "brier")
    line("Brier skill score", "brier_skill", "{:+.4f}")
    line("F1, up class", "f1")
    line("F1 if always predicting up", "f1_if_always_up")
    print()
    line("[diagnostic] pooled AUC", "auc_pooled_diagnostic")
    print("  (the wrong aggregation, kept only so the gap stays visible)\n")

    res.to_csv(out_path, index=False)
    print(f"Written to {out_path}\n")
    return res


# ----------------------------------------------------------------- self-test

def self_test():
    print("self-test")

    s, y = [0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1]
    assert abs(auc_from_scores(s, y) - 1.0) < 1e-12
    assert abs(auc_from_scores([0.4, 0.3, 0.2, 0.1], y) - 0.0) < 1e-12
    assert abs(auc_from_scores([0.5] * 4, y) - 0.5) < 1e-12
    assert not np.isfinite(auc_from_scores([0.1, 0.2], [1, 1]))

    rng = np.random.default_rng(7)
    sc = rng.normal(size=4000)
    yy = (rng.random(4000) < 1 / (1 + np.exp(-sc))).astype(float)
    assert abs(auc_from_scores(sc, yy) - auc_from_scores(1 / (1 + np.exp(-sc)), yy)) < 1e-12

    # THE TEST THAT MATTERS FOR VERSION 2.
    # Twelve rounds, each with a genuine edge, each on its own probability
    # scale because the model was refitted. Pooling them must score lower than
    # averaging the rounds. This is the bug version 1 had.
    rng = np.random.default_rng(3)
    scores, ys, per_round = [], [], []
    for _ in range(12):
        n = 300
        yr = (rng.random(n) < 0.68).astype(float)
        edge = rng.normal(0, 1, n) + 0.25 * yr
        shift = rng.normal(0, 0.9)
        p = 1 / (1 + np.exp(-(edge + shift)))
        per_round.append(auc_from_scores(p, yr))
        scores.append(p); ys.append(yr)
    per_round = np.array(per_round)
    pooled = auc_from_scores(np.concatenate(scores), np.concatenate(ys))
    print(f"  mean of rounds {per_round.mean():.4f}, "
          f"pooled {pooled:.4f}, gap {per_round.mean() - pooled:+.4f}, "
          f"{(per_round > 0.5).sum()} of 12 rounds above 0.500")
    assert per_round.mean() > pooled, \
        "pooling across refitted rounds must lose ranking information"

    # the F1 trap, on planted data
    base = 0.68
    y_up = (rng.random(20000) < base).astype(float)
    always = always_up_f1(y_up)
    coin = threshold_metrics(rng.random(20000), y_up)["f1"]
    assert always > coin
    print(f"  always-up F1 {always:.4f} against a coin flip at {coin:.4f}")

    assert abs(brier(y_up, y_up)) < 1e-12
    assert abs(brier(np.full(20000, 0.5), y_up) - 0.25) < 1e-12
    const = threshold_metrics(np.full(20000, 0.9), y_up)
    assert abs(const["mcc"]) < 1e-12
    print("self-test passed\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default=os.path.join("artifacts", "slide3_metrics.csv"))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--quiet", action="store_true",
                    help="hide the per-round AUCs and the filter trace")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        sys.exit(0)

    self_test()
    run(a.artifacts, a.out, verbose=not a.quiet)
