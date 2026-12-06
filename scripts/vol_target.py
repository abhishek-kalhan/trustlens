"""
vol_target.py (exploratory, 20 September 2026)

Direction is not the only thing worth predicting. Cookson's social signal
paper ties disagreement to volume and volatility, and the attention
literature says posting volume tracks big moves better than their sign.
One run, declared in advance: predict whether the NEXT 3 trading days'
realized volatility exceeds today's trailing 20 day volatility, walk-forward
over the 16 Tier A rounds, logistic, class balanced.

The deciding comparison, stated before running: the social arm (posting
volume, attention surprise, disagreement) against a volatility-persistence
baseline WITHOUT social inputs, per-round AUC, paired sign test. Volatility
is persistent, so the baseline is strong on purpose; social only counts if
it adds on top.

Control before anything is believed: the 20 day trailing mean crowd signal
on 100+ post days at the 3 day horizon, 2020 onward, must reproduce the
recorded AUC 0.4770 within 0.005 (the thin bin diagnostic's own control).

Usage
    python vol_target.py --self-test
    python vol_target.py
Writes artifacts/vol_target.csv and prints the summary.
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
CUTOFFS = [pd.Timestamp(d) for d in pd.date_range("2019-01-01", "2022-10-01", freq="QS")]
RECORDED_CONTROL = 0.4770
BASELINE = ["vol20", "absret1", "vol5_over_vol20"]
SOCIAL = BASELINE + ["log_posts", "post_surprise", "disagreement", "disagreement_change"]
ARMS = {"baseline": BASELINE, "social": SOCIAL}


def sign_p(k, n):
    if n == 0:
        return float("nan")
    return min(1.0, sum(comb(n, i) for i in range(min(k, n - k) + 1)) * 0.5 ** n * 2)


def build():
    sig = pd.read_csv(ART / "a3a7_signal_control.csv.gz", parse_dates=["date"])
    px = pd.read_csv(ART / "model_features_fade.csv.gz", parse_dates=["date"],
                     usecols=["ticker", "date", "close"])
    f = px.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"])
    f = f.merge(sig[["ticker", "date", "post_count", "signal_unweighted"]],
                on=["ticker", "date"], how="left")
    g = f.groupby("ticker", sort=False)
    f["ret1"] = g.close.pct_change()
    f["absret1"] = f.ret1.abs()
    f["vol20"] = g.ret1.transform(lambda s: s.rolling(20).std())
    f["vol5"] = g.ret1.transform(lambda s: s.rolling(5).std())
    f["vol5_over_vol20"] = f.vol5 / f.vol20
    fwd = []
    for _, s in g.ret1:
        r = s.shift(-1).rolling(3).std().shift(-2)
        fwd.append(r)
    f["fwd_vol3"] = pd.concat(fwd)
    f["target"] = np.where(f.fwd_vol3.isna() | f.vol20.isna(), np.nan,
                           (f.fwd_vol3 > f.vol20).astype(float))
    f["log_posts"] = np.log1p(f.post_count.fillna(0))
    f["post_trail"] = g.log_posts.transform(lambda s: s.rolling(20).mean())
    f["post_surprise"] = f.log_posts - f.post_trail
    f["disagreement"] = 1 - (2 * f.signal_unweighted.fillna(0.5) - 1).abs()
    f["disagreement_change"] = g.disagreement.diff()
    f["up_3"] = np.where(g.close.shift(-3).isna(), np.nan,
                         (g.close.shift(-3) > f.close).astype(float))
    f["crowd_smooth"] = g.signal_unweighted.transform(lambda s: s.rolling(20).mean())
    return f


def control(f):
    m = f[(f.date >= "2020-01-01") & (f.post_count >= 100)
          & f.up_3.notna() & f.crowd_smooth.notna()]
    auc = roc_auc_score(m.up_3, m.crowd_smooth)
    print(f"control: crowd smoothed, 100+ posts, 3 days, 2020 on: AUC {auc:.4f} "
          f"(recorded {RECORDED_CONTROL}, tolerance 0.005)")
    if abs(auc - RECORDED_CONTROL) > 0.005:
        sys.exit("control failed, output not to be believed")


def run(f):
    rows = []
    feat_ok = f[SOCIAL].notna().all(axis=1) & f.target.notna()
    for ri, c in enumerate(CUTOFFS, 1):
        e = c + pd.offsets.QuarterBegin(startingMonth=1)
        res_ok = f.date + pd.Timedelta(days=10) < c
        tr = f[feat_ok & (f.date < c) & res_ok]
        te = f[feat_ok & (f.date >= c) & (f.date < e)]
        if len(te) < 100 or len(tr) < 1000:
            continue
        for arm, cols in ARMS.items():
            sc = StandardScaler().fit(tr[cols])
            m = LogisticRegression(max_iter=1000, class_weight="balanced")
            m.fit(sc.transform(tr[cols]), tr.target.astype(int))
            p = m.predict_proba(sc.transform(te[cols]))[:, 1]
            rows.append(dict(round=ri, cutoff=str(c.date()), arm=arm,
                             n_test=len(te), base_rate=round(te.target.mean(), 4),
                             auc=round(roc_auc_score(te.target, p), 4)))
    return pd.DataFrame(rows)


def self_test(f):
    t = f[f.target.notna()].copy().reset_index(drop=True)
    rng = np.random.default_rng(0)
    t["post_surprise"] = t.target + rng.normal(0, 0.5, len(t))
    for c in SOCIAL:
        if c != "post_surprise":
            t[c] = rng.normal(size=len(t))
    global ARMS
    ARMS = {"baseline": BASELINE, "social": SOCIAL}
    r = run(t)
    piv = r.pivot_table(index="round", columns="arm", values="auc")
    gap = (piv.social - piv.baseline).mean()
    print(f"self-test planted: social {piv.social.mean():.3f}, "
          f"baseline {piv.baseline.mean():.3f}")
    assert gap > 0.15, "planted social edge not recovered"
    t2 = t.copy()
    t2["target"] = rng.integers(0, 2, len(t2)).astype(float)
    r2 = run(t2)
    piv2 = r2.pivot_table(index="round", columns="arm", values="auc")
    print(f"self-test coin: social {piv2.social.mean():.3f}")
    assert abs(piv2.social.mean() - 0.5) < 0.02, "structure found in a coin"
    print("self-test passed")


def main():
    f = build()
    if "--self-test" in sys.argv:
        self_test(f)
        return
    control(f)
    res = run(f)
    res.to_csv(ART / "vol_target.csv", index=False)
    piv = res.pivot_table(index="round", columns="arm", values="auc")
    wins = int((piv.social > piv.baseline).sum())
    print(res.groupby("arm").auc.agg(["mean", "min", "max"]).round(4).to_string())
    print(f"base rate mean {res[res.arm == 'social'].base_rate.mean():.3f}")
    print(f"social above 0.5 in {int((piv.social > 0.5).sum())} of {len(piv)} rounds; "
          f"baseline {int((piv.baseline > 0.5).sum())} of {len(piv)}")
    print(f"social beats baseline in {wins} of {len(piv)} rounds, "
          f"sign p {sign_p(wins, len(piv)):.4f}, "
          f"mean gap {(piv.social - piv.baseline).mean():+.4f}")
    print("wrote artifacts/vol_target.csv")
    print("the deciding line is the paired one above; volatility is persistent, so")
    print("only the gap over the baseline counts, not the social AUC level.")


if __name__ == "__main__":
    main()
