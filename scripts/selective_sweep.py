"""
selective_sweep.py (22 September 2026)

Selective accuracy for every model family, the missing layer above the
full-coverage grid. Same walk-forward as expansion_grid.py: one model per
round trained on resolved history, and the confidence band is the previous
round's probability quantiles, so every call was makeable at the time.

Sweep: models logistic, rf, svm_linear, lgbm x arms crowd_market_spread
and everything x cells power300 and thin x horizons 1, 3, 20 x coverages
50, 20, 10 percent. For each: accuracy on called days beside always-up,
random 50, and the best constant on those same days, plus per-side
precision. Every configuration is reported.

Run on the Windows machine (roughly 30 to 45 minutes):
    python scripts/selective_sweep.py
Writes artifacts/selective_sweep.csv and prints the summary.
"""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("eg", REPO / "scripts" / "expansion_grid.py")
eg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eg)

COVERAGES = (0.5, 0.2, 0.1)
MODELS = ["logistic", "rf", "svm_linear", "lgbm"]
ARM_NAMES = ["crowd_market_spread", "everything", "crowd_market", "everything_no_trust"]


def main():
    models = list(MODELS)
    try:
        eg.make("lgbm")
    except Exception:
        models.remove("lgbm")
        print("lightgbm not installed, skipped")
    eg.ARMS["everything_no_trust"] = sorted(
        set(eg.ARMS["crowd_market"] + eg.ARMS["technical"]))
    p = eg.build_panel()
    cells = {"power300": {t.strip() for t in open(eg.ART / "expansion_power300.txt")},
             "thin": {t.strip() for t in open(eg.ART / "expansion_thin_band.txt")}}
    rows = []
    for cell, tickers in cells.items():
        df = p[p.ticker.isin(tickers)]
        for arm_name in ARM_NAMES:
            arm = eg.ARMS[arm_name]
            for h in (1, 3, 20):
                y = f"up_{h}"
                base = df.dropna(subset=arm + [y])
                for mn in models:
                    prev_prob, t0 = None, time.time()
                    for c in eg.CUTOFFS:
                        e = c + pd.offsets.QuarterBegin(startingMonth=1)
                        tr = base[(base.date < c) & (base[f"rescal_{h}"] < c)]
                        te = base[(base.date >= c) & (base.date < e)]
                        if len(te) < 200 or len(tr) < 2000 or te[y].nunique() < 2:
                            continue
                        from sklearn.preprocessing import StandardScaler
                        sc = StandardScaler().fit(tr[arm])
                        mdl = eg.make(mn)
                        mdl.fit(sc.transform(tr[arm]), tr[y].astype(int))
                        prob = eg.prob_of(mdl, sc.transform(te[arm]))
                        if prev_prob is not None:
                            for cov in COVERAGES:
                                hi = np.quantile(prev_prob, 1 - cov / 2)
                                lo = np.quantile(prev_prob, cov / 2)
                                keep = (prob > hi) | (prob < lo)
                                if keep.sum() < 40:
                                    continue
                                yk = te[y].to_numpy()[keep]
                                call = (prob[keep] > hi).astype(float)
                                sells, buys = call == 0, call == 1
                                rows.append(dict(
                                    cell=cell, arm=arm_name, model=mn, horizon=h,
                                    coverage=cov, round=str(c.date()),
                                    acc=(call == yk).mean(), up=yk.mean(),
                                    best_const=max(yk.mean(), 1 - yk.mean()),
                                    sell_prec=(yk[sells] == 0).mean() if sells.any() else np.nan,
                                    buy_prec=(yk[buys] == 1).mean() if buys.any() else np.nan,
                                    n=int(keep.sum())))
                        prev_prob = prob
                    print(f"{cell} {arm_name} {h}d {mn} {time.time()-t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(eg.ART / "selective_sweep.csv", index=False)
    keys = ["cell", "arm", "model", "horizon", "coverage"]
    g = res.groupby(keys).agg(acc=("acc", "mean"), up=("up", "mean"),
                              best_const=("best_const", "mean"),
                              sell_prec=("sell_prec", "mean"),
                              buy_prec=("buy_prec", "mean"),
                              rounds=("acc", "size")).round(4).reset_index()
    g["vs_always_up"] = (g.acc - g.up).round(4)
    g["vs_random"] = (g.acc - 0.5).round(4)
    g.to_csv(eg.ART / "selective_sweep_summary.csv", index=False)
    top = g[g.coverage == 0.1].sort_values("acc", ascending=False).head(15)
    print()
    print("top 15 at 10% coverage:")
    print(top.to_string(index=False))
    print("wrote artifacts/selective_sweep.csv and selective_sweep_summary.csv")


if __name__ == "__main__":
    main()
