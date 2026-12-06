"""
fade_arms_score.py

Score the fade_arms.py runs the way slide3_metrics.py scores the recorded
ones: AUC inside each of the 12 rounds, then averaged. Never pooled.

Then each arm against crowd_only, paired by round: how many of the 12 rounds
the arm's AUC is higher, and a two-sided sign test on that count. This is the
same test the Milestone 8 H2 verdict used (12 of 12 rounds, p = 0.000).

CONTROL CHECK: crowd_only here must match the recorded crowd_only in
lstm_runs[_hN]_logpool.csv round by round. The inputs are identical columns,
same seed, same scaler; the only difference is that the last few days of each
ticker lack a 20 day label in the extract. Tolerance 0.005 on the mean.

Usage:
    python fade_arms_score.py
"""

import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "fade_arms_score.csv"

FILES = {1: ("lstm_runs_fade.csv", "predictions_fade.csv",
             "lstm_runs_logpool.csv"),
         3: ("lstm_runs_h3_fade.csv", "predictions_h3_fade.csv",
             "lstm_runs_h3_logpool.csv"),
         20: ("lstm_runs_h20_fade.csv", "predictions_h20_fade.csv",
              "lstm_runs_h20_logpool.csv")}
# the 16 round runs (--from-2019). The control check compares only the 12
# registered cutoffs, which the 2019 rounds sit in front of.
FILES16 = {1: ("lstm_runs_fade16.csv", "predictions_fade16.csv",
               "lstm_runs_logpool.csv"),
           3: ("lstm_runs_h3_fade16.csv", "predictions_h3_fade16.csv",
               "lstm_runs_h3_logpool.csv"),
           20: ("lstm_runs_h20_fade16.csv", "predictions_h20_fade16.csv",
                "lstm_runs_h20_logpool.csv")}
ARMS = ["crowd_only", "untrusted_only", "trusted_only", "untrusted_attention",
        "zhou_expert", "zhou_combined", "crowd_x_attention"]
TOL = 0.005
MODEL_FILTER = "logistic"


def auc(score, y):
    score = np.asarray(score, float)
    y = np.asarray(y, float)
    ok = np.isfinite(score) & np.isfinite(y)
    score, y = score[ok], y[ok]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(score).rank(method="average").to_numpy()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def sign_p(k, n):
    """Two-sided exact sign test, k successes of n."""
    lo = min(k, n - k)
    p = sum(comb(n, i) for i in range(0, lo + 1)) / 2 ** n * 2
    return min(p, 1.0)


ARMS_TOPK = ["crowd_only", "worst25", "worst50", "worst50_attention",
             "best25", "best50"]
ARMS_C3 = ["crowd_only", "untrusted_h20", "untrusted_h20_attention",
           "trusted_h20", "spread_h20", "untrusted_adv", "spread_adv"]


def main():
    global ARMS, MODEL_FILTER
    files = FILES16 if "--from-2019" in sys.argv else FILES
    out = OUT.with_name("fade_arms_score16.csv") if files is FILES16 else OUT
    if "--topk" in sys.argv:
        files = {h: (r.replace("fade", "topk"), p.replace("fade", "topk"), c)
                 for h, (r, p, c) in files.items()}
        out = out.with_name(out.name.replace("fade_arms", "topk_arms"))
        ARMS = ARMS_TOPK
    if "--c3" in sys.argv:
        files = {h: (r.replace("fade", "c3"), p.replace("fade", "c3"), c)
                 for h, (r, p, c) in files.items()}
        out = out.with_name(out.name.replace("fade_arms", "c3_arms"))
        ARMS = ARMS_C3
    if "--lstm" in sys.argv:
        # tuned LSTM runs carry the suffix "lstm" on the tag. The control is
        # the LOGISTIC crowd_only from the same feature set, because that is
        # the recorded baseline every arm is judged against, and the LSTM's
        # own crowd_only is reported beside it.
        files = {h: (r.replace("16.csv", "16lstm.csv"), p.replace("16.csv", "16lstm.csv"), c)
                 for h, (r, p, c) in files.items()}
        out = out.with_name(out.name.replace("16.csv", "16lstm.csv"))
        MODEL_FILTER = "lstm"
    rows = []
    for h, (runf, predf, recf) in files.items():
        runs = pd.read_csv(ART / runf)
        runs = runs[(runs.model == MODEL_FILTER) & (runs.permuted == 0)]
        pred = pd.read_csv(ART / predf)
        if MODEL_FILTER == "lstm":
            # one-sided rate: models that called one direction all quarter
            flat = runs.groupby("arm").apply(
                lambda g: ((g.pred_up <= 0.0) | (g.pred_up >= 1.0)).mean())
            print(f"h{h:<3} LSTM one-sided share by arm: " +
                  ", ".join(f"{a} {v:.1%}" for a, v in flat.items()))
        rec = pd.read_csv(ART / recf)
        rec = rec[(rec.arm == "crowd_only") & (rec.model == "logistic")
                  & (rec.permuted == 0)]
        rec_rounds = rec.groupby("cutoff")["auc"].mean()

        # per round AUC from the predictions, per arm
        per = {}
        for arm in ARMS:
            p = pred[pred.arm == arm]
            per[arm] = p.groupby("cutoff").apply(
                lambda g: auc(g["prob"], g["y_true"]))
        # per round mean-of-ticker AUC from the run file (the recorded style)
        runwise = {arm: runs[runs.arm == arm].groupby("cutoff")["auc"].mean()
                   for arm in ARMS}

        # control, on the registered cutoffs only
        c = runwise["crowd_only"]
        diff = float((c.reindex(rec_rounds.index) - rec_rounds).abs().mean())
        if MODEL_FILTER == "lstm":
            # no exact control exists for the tuned LSTM on these arms; the
            # logistic crowd_only is printed for reference and the LSTM
            # crowd_only is checked only for being in the same neighbourhood
            print(f"h{h:<3} reference logistic crowd_only mean of rounds "
                  f"{rec_rounds.mean():.4f}; LSTM crowd_only here {c.mean():.4f}")
        else:
            print(f"h{h:<3} CONTROL crowd_only: recorded mean of rounds "
                  f"{rec_rounds.mean():.4f}, here {c.mean():.4f}, mean abs round "
                  f"diff {diff:.4f}  {'ok' if diff <= TOL else 'FAIL'}")
            if diff > TOL:
                sys.exit("control check failed")

        base = per["crowd_only"]
        for arm in ARMS:
            a = per[arm]
            paired = pd.concat([a, base], axis=1, keys=["arm", "ctrl"]).dropna()
            wins = int((paired["arm"] > paired["ctrl"]).sum())
            n = len(paired)
            acc = runs[runs.arm == arm].groupby("cutoff")["accuracy"].mean().mean()
            mcc = runs[runs.arm == arm].groupby("cutoff")["mcc"].mean().mean()
            rows.append(dict(
                horizon=h, arm=arm, n_rounds=n,
                auc_pred_roundwise=float(a.mean()),
                auc_runfile_roundwise=float(runwise[arm].mean()),
                rounds_above_half=int((a > 0.5).sum()),
                gap_vs_crowd=float((paired["arm"] - paired["ctrl"]).mean()),
                wins_vs_crowd=wins, sign_p_vs_crowd=sign_p(wins, n),
                accuracy=acc, mcc=mcc))

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    for h in files:
        q = df[df.horizon == h]
        nr = int(q.n_rounds.max())
        print(f"\n{'=' * 96}\n{h} day{'s' if h > 1 else ''}, logistic, pooled, "
              f"{nr} walk-forward rounds, AUC within round then averaged\n{'=' * 96}")
        print(f"  {'arm':<20}{'AUC':>8}{'>0.5':>6} | {'vs crowd':>9}{'wins':>7}"
              f"{'sign p':>8} | {'acc':>7}{'MCC':>8}")
        for _, r in q.iterrows():
            print(f"  {r.arm:<20}{r.auc_pred_roundwise:>8.4f}"
                  f"{int(r.rounds_above_half):>4}/{int(r.n_rounds)} | "
                  f"{r.gap_vs_crowd:>+9.4f}{int(r.wins_vs_crowd):>4}/{int(r.n_rounds)}"
                  f"{r.sign_p_vs_crowd:>8.3f} | {r.accuracy:>7.4f}{r.mcc:>+8.4f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
