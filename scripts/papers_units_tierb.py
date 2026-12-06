"""papers_units_tierb.py

Table A from papers_units_table.py, run on the Tier B extracts. Same rule: each
raw signal becomes an up/down call at a threshold fixed at the signal's median
on the training window, then scored on the test window. Nothing is fitted to
the test answer. Reporting in the papers' units, not a new test.

Tier B differences, stated: training window is 2023 (the extract starts
2022-12-30), test window is 2024-01-01 onward, the same split the walk-forward
rounds use. Zhou's gate columns are not in the Tier B extract, so the two Zhou
rows are absent. Both extracts run, all posts and pre-close.

Usage:
  python papers_units_tierb.py --self-test
  python papers_units_tierb.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from papers_units_table import classify, rank_auc  # identical logic by import

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
SPLIT = "2024-01-01"
SMOOTH_K = 20
HORIZONS = [1, 3, 20]
MIN_ROWS = 200
ALWAYS_UP = {1: 0.520, 3: 0.534, 20: 0.566}
CONFIGS = {"registered": dict(smooth=SMOOTH_K, min_posts=100),
           "faithful": dict(smooth=1, min_posts=0)}
SIGNALS = [("crowd", "signal_unweighted"), ("trusted", "signal_top"),
           ("spread", "spread_top_bot")]


def load(extract):
    d = pd.read_csv(ART / f"model_features_{extract}.csv.gz")
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    d["post_count"] = np.expm1(d["log_posts"])
    g = d.groupby("ticker", sort=False)["close"]
    for h in HORIZONS:
        r = g.shift(-h) / d["close"] - 1
        d[f"up_{h}"] = np.where(r.isna(), np.nan, (r > 0).astype(float))
    return d


def control(d, extract):
    te = d[d["date"] >= SPLIT]
    for h in HORIZONS:
        rate = float(te[f"up_{h}"].dropna().mean())
        ok = abs(rate - ALWAYS_UP[h]) <= 0.01
        print(f"  control {extract} always-up h{h}: {rate:.3f} recorded {ALWAYS_UP[h]:.3f} {'ok' if ok else 'FAIL'}")
        if not ok:
            sys.exit("control failed")


def table_a(d, extract):
    rows = []
    for cfg, o in CONFIGS.items():
        for label, col in SIGNALS:
            s = d.copy()
            s["sig"] = s[col]
            if o["smooth"] > 1:
                s["sig"] = s.groupby("ticker", sort=False)["sig"].transform(
                    lambda x: x.rolling(o["smooth"], min_periods=max(2, o["smooth"] // 2)).mean())
            s = s[s["post_count"] >= o["min_posts"]]
            tr = s["date"] < SPLIT
            for h in HORIZONS:
                up = f"up_{h}"
                sub_tr = s.loc[tr & s[up].notna() & s["sig"].notna()]
                sub = s.loc[~tr & s[up].notna() & s["sig"].notna()]
                if len(sub) < MIN_ROWS or len(sub_tr) < MIN_ROWS:
                    rows.append(dict(extract=extract, config=cfg, signal=label, horizon=h,
                                     n=len(sub), n_train=len(sub_tr), note="too few rows"))
                    continue
                thr = float(sub_tr["sig"].median())
                train_base = float(sub_tr[up].mean())
                pred = (sub["sig"] > thr).astype(float).to_numpy()
                m = classify(pred, sub[up].to_numpy(), train_base)
                rows.append(dict(extract=extract, config=cfg, signal=label, horizon=h,
                                 n=len(sub), n_train=len(sub_tr), n_tickers=sub["ticker"].nunique(),
                                 threshold=thr, auc=rank_auc(sub["sig"], sub[up]), **m))
    return pd.DataFrame(rows)


def show(df):
    for extract in df.extract.unique():
        for cfg in CONFIGS:
            sub = df[(df.extract == extract) & (df.config == cfg) & df.accuracy.notna()]
            if sub.empty:
                continue
            print("")
            print(f"{extract}, {cfg} configuration")
            print(f"  {'signal':<9}{'h':>3}{'n':>7}{'acc':>8}{'majority':>10}{'vs crowd':>10}{'mcc':>8}{'auc':>8}")
            for h in HORIZONS:
                base = sub[(sub.signal == "crowd") & (sub.horizon == h)]
                base_acc = float(base.accuracy.iloc[0]) if len(base) else np.nan
                for _, r in sub[sub.horizon == h].iterrows():
                    vs = r.accuracy - base_acc if r.signal != "crowd" else 0.0
                    print(f"  {r.signal:<9}{int(r.horizon):>3}{int(r.n):>7}{r.accuracy:>8.4f}"
                          f"{r.majority_baseline:>10.4f}{vs:>+10.4f}{r.mcc:>+8.4f}{r.auc:>8.4f}")


def self_test():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000).astype(float)
    good = y + rng.normal(0, 0.8, 2000)
    m = classify((good > np.median(good)).astype(float), y, 0.5)
    assert m["accuracy"] > 0.62 and m["mcc"] > 0.2, m
    noise = rng.normal(size=2000)
    m2 = classify((noise > 0).astype(float), y, 0.5)
    assert abs(m2["accuracy"] - 0.5) < 0.05 and abs(m2["mcc"]) < 0.08, m2
    assert rank_auc(good, y) > 0.7 and abs(rank_auc(noise, y) - 0.5) < 0.05
    print("self-test passed: classify and rank_auc recover a planted signal and reject noise")


def main():
    if "--self-test" in sys.argv:
        return self_test()
    out = []
    for extract in ("tierb", "tierb_preclose"):
        d = load(extract)
        control(d, extract)
        out.append(table_a(d, extract))
    df = pd.concat(out, ignore_index=True)
    df.to_csv(ART / "papers_units_tierb.csv", index=False)
    show(df)
    print(f"\nwrote {ART / 'papers_units_tierb.csv'}")


if __name__ == "__main__":
    main()
