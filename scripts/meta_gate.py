"""
meta_gate.py (exploratory, 20 September 2026)

Meta-labeling in the Lopez de Prado sense, on the Tier A grid predictions.
The primary model keeps its job (direction). A second walk-forward logistic
is trained to predict whether the primary call will be correct, and its
probability is used as a gate: only call when the meta model is confident.

The question this answers, stated before running: trust features failed at
predicting direction. Do they carry information about WHEN the direction
model is right? The deciding comparison is the trust-feature gate against
the same gate WITHOUT trust features, at matched coverage, paired by round.
If trust does not beat its own ablation, trust carries nothing here either.
The primary model's own confidence (distance from 0.5) is the third gate,
as the no-model baseline (the P2 selective machinery).

Rules carried over: everything is computed within a round and averaged over
rounds; gate thresholds come from the PREVIOUS round's score distribution
(the walkforward band from P2b, the quotable one); meta training rows must
have labels resolved before the test round's cutoff; Tier A only.

Inputs: artifacts/p3_pred_h{3,20}_up_all_logistic.csv.gz (regenerated
20 September, logistic, arms market_only and crowd_market) and
artifacts/model_features_fade.csv.gz for the meta features.

Control before anything is believed: per-round AUC recomputed from the
prediction files must match artifacts/p3_grid.csv, and the market_only
20 day cell must sit within 0.005 of the recorded 0.5522 with rounds
above 0.5 matching the recorded 14 of 16.

Usage
    python meta_gate.py --self-test
    python meta_gate.py
Writes artifacts/meta_gate.csv and prints the summary.
"""

import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"

CUTOFFS = [str(d.date()) for d in pd.date_range("2019-01-01", "2022-10-01", freq="QS")]
CELLS = [(20, "market_only"), (20, "crowd_market"), (3, "market_only"), (3, "crowd_market")]
COVERAGES = [0.5, 0.3, 0.2]
FIRST_TEST_ROUND = 4          # rounds 1-3 are the first meta training set
RECORDED_A9 = 0.5522          # Tier A logistic market_only, 20 days
RECORDED_A9_ROUNDS = 14       # of 16 above 0.5

CONF = ["gate_conf"]
BASE = ["gate_conf", "log_posts", "f_volume", "f_volatility", "disagreement"]
TRUST = BASE + ["spread_top_bot", "signal_top", "signal_bot", "signal_exp",
                "log_n_top", "log_n_bot", "flag_top_fallback",
                "flag_bot_fallback", "scored_share"]
GATES = {"confidence": CONF, "meta_no_trust": BASE, "meta_trust": TRUST}


def sign_p(k, n):
    if n == 0:
        return float("nan")
    return min(1.0, sum(comb(n, i) for i in range(min(k, n - k) + 1)) * 0.5 ** n * 2)


def fit_meta(Xtr, ytr, Xte):
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xte), 0.5)
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=1000, class_weight="balanced")
    m.fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


def run_cell(df, h, feats_all):
    rounds = sorted(df["round"].unique())
    scores = {g: {} for g in GATES}
    kept_rows = {}
    for r in rounds:
        te = df[df["round"] == r]
        kept_rows[r] = te
        cutoff = pd.Timestamp(CUTOFFS[r - 1])
        tr = df[(df["round"] < r) & (df.res_date < cutoff)]
        for g, cols in GATES.items():
            if g == "confidence":
                scores[g][r] = te.gate_conf.to_numpy()
            elif r < FIRST_TEST_ROUND or len(tr) < 200:
                scores[g][r] = None
            else:
                scores[g][r] = fit_meta(tr[cols].to_numpy(float),
                                        tr.meta_y.to_numpy(int),
                                        te[cols].to_numpy(float))
    out = []
    for g in GATES:
        for cov in COVERAGES:
            for r in rounds:
                if r < FIRST_TEST_ROUND + 1:
                    continue
                s_prev, s_now = scores[g].get(r - 1), scores[g].get(r)
                if s_prev is None or s_now is None:
                    continue
                thr = np.quantile(s_prev, 1 - cov)
                te = kept_rows[r]
                keep = s_now >= thr
                if keep.sum() < 10:
                    continue
                k = te[keep]
                called_acc = (k.side == k.y_true).mean()
                buys = k[k.side == 1]
                out.append(dict(horizon=h, gate=g, coverage=cov, round=r,
                                n_called=int(keep.sum()),
                                realized_cov=round(keep.mean(), 3),
                                called_acc=round(called_acc, 4),
                                buy_precision=round((buys.y_true == 1).mean(), 4) if len(buys) else np.nan,
                                alwaysup_on_buys=round((te[keep].y_true == 1).mean(), 4)))
    return pd.DataFrame(out)


def summarise(res, arm):
    rows = []
    for (h, cov), grp in res.groupby(["horizon", "coverage"]):
        piv = grp.pivot_table(index="round", columns="gate", values="called_acc")
        piv = piv.dropna()
        if len(piv) == 0:
            continue
        r = dict(arm=arm, horizon=h, coverage=cov, rounds=len(piv))
        for g in GATES:
            if g in piv:
                r[g] = round(piv[g].mean(), 4)
        if "meta_trust" in piv and "meta_no_trust" in piv:
            w = int((piv.meta_trust > piv.meta_no_trust).sum())
            r["trust_wins_vs_no_trust"] = f"{w} of {len(piv)}"
            r["p_sign"] = round(sign_p(w, len(piv)), 3)
            r["trust_gap_pp"] = round(100 * (piv.meta_trust - piv.meta_no_trust).mean(), 2)
        if "meta_trust" in piv and "confidence" in piv:
            w2 = int((piv.meta_trust > piv.confidence).sum())
            r["trust_wins_vs_confidence"] = f"{w2} of {len(piv)}"
        rows.append(r)
    return pd.DataFrame(rows)


def prepare(h, arm, feats, cal_pos, grid):
    p = ART / f"p3_pred_h{h}_up_all_logistic.csv.gz"
    df = pd.read_csv(p, parse_dates=["date"])
    df = df[(df.arm == arm) & (df.model == "logistic")].copy()
    if df.empty:
        sys.exit(f"no rows for {arm} in {p.name}; run p3_grid.py for that arm first")
    rec = grid[(grid.horizon == h) & (grid.arm == arm) & (grid.model == "logistic")
               & (grid.target == "up") & (grid.period == "all")]
    for r, g in df.groupby("round"):
        here = roc_auc_score(g.y_true, g.prob)
        there = rec[rec["round"] == r].auc
        if len(there) and abs(here - float(there.iloc[0])) > 1e-6:
            sys.exit(f"control failed: round {r} AUC {here:.6f} vs grid {float(there.iloc[0]):.6f}")
    df["side"] = (df.prob > 0.5).astype(int)
    df["meta_y"] = (df.side == df.y_true).astype(int)
    df["gate_conf"] = (df.prob - 0.5).abs()
    df = df.merge(feats, on=["ticker", "date"], how="left")
    pos = df.date.map(cal_pos)
    res_idx = (pos + h).clip(upper=len(cal_pos) - 1)
    inv = {v: k for k, v in cal_pos.items()}
    df["res_date"] = res_idx.map(inv)
    miss = df[TRUST].isna().mean().max()
    if miss > 0.01:
        sys.exit(f"feature merge lost {miss:.1%} of rows")
    df[TRUST] = df[TRUST].fillna(0.0)
    return df


def self_test():
    rng = np.random.default_rng(0)
    rows = []
    for r in range(1, 13):
        n = 600
        trust_f = rng.normal(size=n)
        planted = trust_f > 1.0
        correct = np.where(planted, rng.random(n) < 0.75, rng.random(n) < 0.5)
        prob = np.where(rng.random(n) < 0.5, 0.55, 0.45)
        y = np.where(correct, (prob > 0.5).astype(int), 1 - (prob > 0.5).astype(int))
        rows.append(pd.DataFrame(dict(round=r, prob=prob, y_true=y,
                                      spread_top_bot=trust_f)))
    df = pd.concat(rows, ignore_index=True)
    df["side"] = (df.prob > 0.5).astype(int)
    df["meta_y"] = (df.side == df.y_true).astype(int)
    df["gate_conf"] = (df.prob - 0.5).abs()
    for c in TRUST:
        if c not in df:
            df[c] = rng.normal(size=len(df))
    df["res_date"] = pd.Timestamp("2000-01-01")
    global CUTOFFS
    CUTOFFS = [str(pd.Timestamp("2030-01-01").date())] * 16
    res = run_cell(df, 3, None)
    s = summarise(res, "selftest")
    row = s[(s.coverage == 0.5)].iloc[0]
    gap = row.meta_trust - row.meta_no_trust
    print(f"self-test planted: trust gate {row.meta_trust:.3f}, "
          f"no-trust gate {row.meta_no_trust:.3f}, gap {gap:+.3f}")
    assert gap > 0.03, "planted trust edge not recovered"
    df["meta_y"] = rng.integers(0, 2, len(df))
    df["y_true"] = np.where(df.meta_y == 1, df.side, 1 - df.side)
    res2 = run_cell(df, 3, None)
    s2 = summarise(res2, "selftest")
    gap2 = s2[(s2.coverage == 0.5)].iloc[0]
    g2 = gap2.meta_trust - gap2.meta_no_trust
    print(f"self-test coin: gap {g2:+.3f}")
    assert abs(g2) < 0.03, "gate finds structure in a coin"
    print("self-test passed")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return
    feats = pd.read_csv(ART / "model_features_fade.csv.gz", parse_dates=["date"])
    need = [c for c in set(BASE + TRUST) if c != "gate_conf" and c != "disagreement"]
    missing = [c for c in need if c not in feats.columns]
    if missing:
        sys.exit(f"extract lacks {missing}")
    feats["disagreement"] = 1 - (2 * feats.signal_unweighted - 1).abs()
    cal = np.sort(feats.date.unique())
    cal_pos = {d: i for i, d in enumerate(pd.DatetimeIndex(cal))}
    keep = ["ticker", "date"] + [c for c in set(BASE + TRUST) if c not in ("gate_conf",)]
    feats = feats[keep].drop_duplicates(["ticker", "date"])
    grid = pd.read_csv(ART / "p3_grid.csv")

    a9 = grid[(grid.horizon == 20) & (grid.arm == "market_only")
              & (grid.model == "logistic") & (grid.target == "up") & (grid.period == "all")]
    mean_auc, above = a9.auc.mean(), int((a9.auc > 0.5).sum())
    print(f"control A9: mean AUC {mean_auc:.4f} (recorded {RECORDED_A9}), "
          f"{above} of {len(a9)} rounds above 0.5 (recorded {RECORDED_A9_ROUNDS} of 16)")
    if abs(mean_auc - RECORDED_A9) > 0.005 or above != RECORDED_A9_ROUNDS:
        sys.exit("control failed against the recorded A9 cell")

    all_res, all_sum = [], []
    for h, arm in CELLS:
        df = prepare(h, arm, feats, cal_pos, grid)
        res = run_cell(df, h, None)
        res["arm"] = arm
        all_res.append(res)
        all_sum.append(summarise(res, arm))
        print(f"cell {arm} {h}d done, {len(res)} gate-round rows")
    res = pd.concat(all_res, ignore_index=True)
    res.to_csv(ART / "meta_gate.csv", index=False)
    summary = pd.concat(all_sum, ignore_index=True)
    summary.to_csv(ART / "meta_gate_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("wrote artifacts/meta_gate.csv and meta_gate_summary.csv")
    print("reading guide: called_acc means accuracy on the days the gate lets through.")
    print("the deciding column is trust_wins_vs_no_trust with p_sign beside it.")


if __name__ == "__main__":
    main()
